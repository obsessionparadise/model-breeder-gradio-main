"""
Model Breeder — Gradio Edition
================================
A Gradio front-end for the streaming Stable Diffusion checkpoint-merging
engine in engine.py: Checkpoint x Checkpoint merging (8 methods + per-block
weights + VAE baking), Checkpoint + LoRA baking, standalone VAE baking,
merge-metadata inspection, and SD1.5/SDXL/Z-Image/Krea2/Anima image
generation.

Run (Windows):  webui.bat           (first run builds a venv + installs everything)
Run (any OS):   pip install -r requirements.txt  &&  python app.py   (from the main folder; the code lives in core/)

By default the server listens on 127.0.0.1 ONLY (this machine). Use --listen
to expose it on your LAN and/or --share for a public link; both should be
combined with --auth user:password because the app can read and write files
in its workspace.

Data lives in ./model_breeder_data/{input,output} next to this file by
default (override with the MODEL_BREEDER_DIR environment variable).
"""
from __future__ import annotations

# Environment tweaks — must happen before gradio / huggingface_hub are imported.
import os

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')       # no telemetry from a local tool
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')    # noisy on Windows without Developer Mode
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
# A stalled Hugging Face download must fail in seconds, not hang the (single) job slot forever.
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '30')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '15')

import argparse
import functools
import html
import json
import logging
import logging.handlers
import math
import struct
import tempfile
import threading
import time
import traceback
import warnings
import weakref
from pathlib import Path

from boot import BOOT                       # start-up log (shown on the splash screen)
from setup_workspace import setup_workspace

# Workspace first: Gradio's upload/preview cache lives INSIDE it (<data>/cache/gradio) instead of the
# system temp folder, so (a) uploads are MOVED into place on the same drive instead of copied, and
# (b) it can be cleaned by this app (see delete_cache / _purge_old_cache) rather than growing forever.
with BOOT.step('workspace', 'Preparing the workspace'):
    WS = setup_workspace()
    _CACHE_DIR = WS.data_dir / 'cache' / 'gradio'
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('GRADIO_TEMP_DIR', str(_CACHE_DIR))

with BOOT.step('gradio', 'Loading the interface library'):
    import gradio as gr
    from starlette.middleware import Middleware
try:
    from safetensors import SafetensorError as _SafetensorError
except ImportError:           # very old safetensors
    class _SafetensorError(Exception):
        pass

# Gradio 6 moved theme/css to launch()-time but still honors them on Blocks();
# this just silences the resulting deprecation notice.
warnings.filterwarnings('ignore', message='.*moved from the Blocks constructor.*')
# Harmless deprecation chatter from inside Gradio's own pandas usage; it would otherwise fill the console.
for _msg in ('.*copy keyword is deprecated.*', '.*no_silent_downcasting.*', '.*upcast_vae.*is deprecated.*'):
    warnings.filterwarnings('ignore', message=_msg)

with BOOT.step('torch', 'Loading the tensor engine (PyTorch)'):
    import dit
    import engine
    import local_parts
    import guards
import security
import dialogs
import imagemeta
import paths
import memtrim
import boot
import devicecare
import resources
import updater
import updates
import relpage
import i18n
from typing import Optional
import settings
import splash
import ui_parts as ui
import icons
import library_js
import sound_js
import dna
import downloader
import warmup
from theme import THEME, CSS



class _DropTorchvisionNotice(logging.Filter):
    """transformers says every start that image processors "require torchvision" and falls back to the PIL ones.
    The fallback is what this app wants (torchvision is not installed), so the notice is only noise."""

    def filter(self, record: logging.LogRecord) -> bool:
        return 'requires torchvision (not installed); falling back to' not in record.getMessage()


logging.getLogger('transformers.utils.import_utils').addFilter(_DropTorchvisionNotice())
logger = logging.getLogger('model_breeder')

# ─────────────────────────────────────────────────────────────────────────
# Workspace — the full folder tree is created the moment this module is
# imported, so the app always has somewhere to read and write.
# ─────────────────────────────────────────────────────────────────────────
DATA_DIR = WS.data_dir
LOCK = security.AppLock(DATA_DIR)      # the app lock (Settings -> Security); gate installed in main()
INPUT_DIR = WS.input_dir
CHECKPOINTS_DIR = WS.checkpoints_dir
LORAS_DIR = WS.loras_dir
VAE_DIR = WS.vae_dir
TEXT_ENCODERS_DIR = WS.text_encoders_dir
DIFFUSERS_REPOS_DIR = WS.diffusers_repos_dir
OUTPUT_DIR = WS.output_dir
OUTPUT_CKPT_DIR = WS.output_checkpoints_dir
OUTPUT_IMAGES_DIR = WS.output_images_dir
QUANTIZED_DIR = WS.output_quantized_dir
OTHER_DIR = DATA_DIR / 'input' / 'other'      # downloads that are not a checkpoint / LoRA / VAE


def _setup_logging() -> None:
    """Rotating UTF-8 log file under the workspace (created lazily, so merely
    importing this module never holds a file open — which on Windows locks it).
    Unexpected errors are written here WITH their traceback."""
    if logger.handlers:
        return
    logger.setLevel(logging.INFO)
    try:
        log_dir = DATA_DIR / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_dir / 'app.log', maxBytes=1_000_000, backupCount=3, encoding='utf-8', delay=True)
        fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(fh)
    except OSError:
        logger.addHandler(logging.NullHandler())

    class _DropWinReset(logging.Filter):
        # Closing a browser tab on Windows makes asyncio's Proactor loop log a harmless
        # "ConnectionResetError: [WinError 10054]" traceback. It is noise, not a fault.
        def filter(self, record: logging.LogRecord) -> bool:
            return 'WinError 10054' not in record.getMessage() and 'WinError 64' not in record.getMessage()
    logging.getLogger('asyncio').addFilter(_DropWinReset())


# ─────────────────────────────────────────────────────────────────────────
# Session cleanup. Gradio keeps a closed tab's State for up to an hour; for a loaded multi-GB model that
# is far too long. Sessions register themselves when they load a model, and the `unload` event (tab closed
# or refreshed) frees the model as soon as no job is using it.
# ─────────────────────────────────────────────────────────────────────────
_SESSIONS: "weakref.WeakValueDictionary[str, engine.ImageGenSession]" = weakref.WeakValueDictionary()


def _remember_session(request, session) -> None:
    h = getattr(request, 'session_hash', None)
    if h:
        _SESSIONS[h] = session


def _unload_when_idle(session, timeout_s: float = 900.0) -> None:
    """Unload `session`'s model in the background, waiting (up to 15 min) for any running job to finish
    first — never pulling a model out from under a generation that is still using it."""
    if session is None or getattr(session, 'pipe', None) is None:
        return

    def _work():
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                with guards.JOB_LOCK.acquire('Freeing memory'):
                    session.unload()
                    logger.info('released the model of a closed session')
                return
            except guards.InsufficientResourceError:
                time.sleep(1.0)
    import threading
    threading.Thread(target=_work, daemon=True, name='free-session').start()


def _on_tab_closed(request: gr.Request):
    _unload_when_idle(_SESSIONS.pop(getattr(request, 'session_hash', None), None))


def _in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


# ─────────────────────────────────────────────────────────────────────────
# Shared small helpers
# ─────────────────────────────────────────────────────────────────────────
def _fmt_size(nbytes: int) -> str:
    return ui.fmt_size(nbytes)


def _md_escape(text: str) -> str:
    """File names go into Markdown: neutralise pipes and markup."""
    return html.escape(text).replace('|', '\\|').replace('`', "'")


UPLOAD_DESTINATIONS = {
    'Auto-detect (recommended)': None,
    'Checkpoint (SD1.5 / SDXL)': CHECKPOINTS_DIR,
    'LoRA': LORAS_DIR,
    'VAE': VAE_DIR,
    'Model Breeder quantized archive': QUANTIZED_DIR,
}


def _classify_upload(src: Path) -> Path:
    """Content-sniff an uploaded file to pick its destination subfolder
    (LoRAs / VAEs are recognisable by tensor names; anything else is a checkpoint)."""
    try:
        if engine.is_quantized_archive(src):
            return QUANTIZED_DIR
        if engine.is_lora_file(src):
            return LORAS_DIR
        if engine.is_vae_file(src):
            return VAE_DIR
        if src.suffix.lower() == '.safetensors' and local_parts.kind_of(src, 'te'):
            return TEXT_ENCODERS_DIR
    except Exception:
        pass
    return CHECKPOINTS_DIR


def _is_gradio_temp(path: Path) -> bool:
    """True if path lives in Gradio's own upload cache (safe to move/delete)."""
    try:
        roots = {Path(tempfile.gettempdir()).resolve()}
        if os.environ.get('GRADIO_TEMP_DIR'):
            roots.add(Path(os.environ['GRADIO_TEMP_DIR']).resolve())
        rp = path.resolve()
        return any(r == rp or r in rp.parents for r in roots)
    except Exception:
        return False


def upload_to_input(files, destination_label):
    """Move uploaded files from Gradio's temp cache into the workspace.
    No size cap (SD checkpoints are 2-7 GB). Gradio's temp copy is MOVED, not copied, so a 7 GB upload
    doesn't sit on disk twice. Never overwrites an existing model — a name clash gets a ' (1)' suffix.
    Returns (library HTML, cleared upload widget)."""
    forced_dest = UPLOAD_DESTINATIONS.get(destination_label)
    added = 0
    for f in (files or []):
        src = Path(getattr(f, 'name', None) or str(f))
        try:
            dest_dir = forced_dest if forced_dest is not None else _classify_upload(src)
            dest = guards.atomic_copy_into(src, dest_dir, delete_source=_is_gradio_temp(src))
            logger.info('uploaded %s -> %s', src.name, dest)
            added += 1
        except Exception as e:
            logger.warning('upload of %s failed: %s', src.name, e)
            _toast('warn', f'Could not add {src.name}: {e}')
    if added:
        _toast('info', f'Added {added} file{"s" if added != 1 else ""} to your library')
    return library_view(), None


# ── Security (app lock) ────────────────────────────────────────────────────
SEC_OFF = 'Off'
SEC_METHODS = [SEC_OFF] + [security.METHOD_LABELS[m] for m in security.METHODS]
SEC_IDLE_LABELS = list(security.IDLE_CHOICES)


def _sec_method_key(label):
    for k, v in security.METHOD_LABELS.items():
        if v == label:
            return k
    return None


def _sec_idle_label(minutes: int) -> str:
    for lbl, m in security.IDLE_CHOICES.items():
        if m == minutes:
            return lbl
    return 'Never'


def security_status_html() -> str:
    if not LOCK.enabled:
        return ('<div class="mb-notice mb-notice-warn"><b>App lock is off.</b> Anyone who can open this page can use the app. '
                'Choose a method below to require a passcode, password or pattern.</div>')
    if LOCK.method == security.DAMAGED:
        return ('<div class="mb-notice mb-notice-bad"><b>The lock file is damaged</b>, so the app stays locked. '
                'Run <code>python app.py --reset-lock</code> to remove it.</div>')
    idle = LOCK.idle_minutes
    return (f'<div class="mb-notice mb-notice-ok"><b>App lock is on</b> — {html.escape(security.METHOD_LABELS[LOCK.method])}. '
            + (f'Locks itself after {idle} minutes without activity.' if idle else 'No automatic locking.')
            + '</div>')


def sec_load():
    """Initial / refreshed state of the Security card: (status, method radio, current-secret group, current text box,
    current pattern pad, idle dropdown)."""
    on = LOCK.enabled and LOCK.method != security.DAMAGED
    m = LOCK.method if on else None
    return (security_status_html(), security.METHOD_LABELS.get(m, SEC_OFF), gr.update(visible=on),
            gr.update(visible=on and m != 'pattern', label=f'Current {security.METHOD_LABELS.get(m, "secret").lower()}'),
            gr.update(visible=on and m == 'pattern'), _sec_idle_label(LOCK.idle_minutes))


def sec_after():
    """Refresh the Security card after a save without touching the method radio (a failed save must not undo the choice)."""
    r = sec_load()
    return (r[0],) + tuple(r[2:])


def sec_groups(method_label):
    return (gr.update(visible=method_label == 'Passcode'), gr.update(visible=method_label == 'Password'),
            gr.update(visible=method_label == 'Pattern'))


def load_ui_settings() -> str:
    return json.dumps(settings.load(DATA_DIR))


def save_ui_settings(raw: str):
    if isinstance(raw, str) and 0 < len(raw) <= settings.MAX_BYTES:
        try:                                   # the server owns the resource mode; a stale browser copy must not revert it
            data = json.loads(raw)
            if isinstance(data, dict):
                data['res_mode'] = resources.current()
                raw = json.dumps(data)
        except ValueError:
            pass
        settings.save(DATA_DIR, raw)


# ── Resource mode + Device Care ───────────────────────────────────────────
def on_res_mode(label):
    """Both mode selectors (header and Settings) end up here: apply the mode, remember it, and keep the other
    selector, the description card and the header refresh interval in step."""
    k = resources.key_for(label)
    resources.apply(k)
    settings.patch(DATA_DIR, res_mode=k)
    lab = resources.label_for(k)
    return lab, lab, resources.info_html(k), gr.Timer(value=resources.poll_seconds(k))


def load_res_mode():
    k = resources.current()
    lab = resources.label_for(k)
    return lab, lab, resources.info_html(k), gr.Timer(value=resources.poll_seconds(k))


def on_mem(low_ram, idle_label):
    devicecare.CARE.set_prefs(low_ram=bool(low_ram), idle_min=devicecare.idle_minutes(idle_label))
    return gr.update(visible=bool(low_ram))


def load_mem():
    p = devicecare.CARE.prefs
    return bool(p['low_ram']), gr.update(value=devicecare.IDLE_LABELS[p['idle_min']], visible=bool(p['low_ram']))


def _unload_idle_models() -> int:
    """Low-RAM watcher: unload every loaded image model (the job lock is taken so a job can never lose its model)."""
    n = 0
    for sess in list(_SESSIONS.values()):
        if getattr(sess, 'pipe', None) is None:
            continue
        try:
            with guards.JOB_LOCK.acquire('Freeing memory'):
                sess.unload()
            n += 1
        except Exception:
            continue                      # a job started in the meantime: leave the model alone
    return n


def care_card():
    return devicecare.html_card()


def on_care(track, pace_label, custom_mbps, budget_gb, ram_warn):
    devicecare.CARE.set_prefs(track=bool(track), pace=devicecare.pace_key(pace_label), pace_custom_mbps=custom_mbps,
                              budget_gb=budget_gb, ram_warn=bool(ram_warn))
    return devicecare.html_card()


def load_care():
    p = devicecare.CARE.prefs
    return (p['track'], devicecare.PACE_LABELS[p['pace']], p['pace_custom_mbps'], p['budget_gb'], p['ram_warn'],
            devicecare.html_card())


def care_tick(last_html):
    now = devicecare.html_card()
    if now == last_html:
        return gr.skip(), last_html
    return now, now


def refresh_all_dropdowns():
    ckpts_in = engine.list_checkpoints(CHECKPOINTS_DIR) or []
    ckpts_out = engine.list_checkpoints(OUTPUT_CKPT_DIR) or []
    loras = engine.list_loras(LORAS_DIR) or []
    vaes = engine.list_vaes(VAE_DIR) or []
    # The Image Generator / Metadata Reader can use either a fresh output/
    # result or an input/ checkpoint directly.
    gen_ckpts = sorted([f'[input] {n}' for n in ckpts_in] + [f'[output] {n}' for n in ckpts_out])
    meta_ckpts = list(gen_ckpts)
    quant_archives = engine.list_quantized_archives(QUANTIZED_DIR) or []
    return ckpts_in, loras, vaes, gen_ckpts, meta_ckpts, quant_archives


def _resolve_prefixed_choice(choice: str, default_dir: Path) -> Path:
    for prefix, base in (('[input] ', CHECKPOINTS_DIR), ('[output] ', OUTPUT_CKPT_DIR)):
        if choice.startswith(prefix):
            return guards.safe_child(base, choice[len(prefix):])
    return guards.safe_child(default_dir, choice)


def _resolve_meta_choice(choice: str) -> Path:
    return _resolve_prefixed_choice(choice, CHECKPOINTS_DIR)


def _resolve_gen_ckpt_choice(choice: str) -> Path:
    return _resolve_prefixed_choice(choice, OUTPUT_CKPT_DIR)


def _scrub(text) -> str:
    """Hide the workspace location from anything shown in the browser: the person who sees the page is not always
    the person who owns the machine (--listen / --share), and a full path is noise either way."""
    text = str(text)
    for root in {str(DATA_DIR), str(DATA_DIR).replace('\\', '/')}:
        if root:
            text = text.replace(root, '<workspace>')
    return text


def _short_file_error(e: BaseException):
    """A short, friendly message for the file problems that are expected in normal use (a file removed or replaced
    after the dropdown was filled, one still open in another program, a damaged or half-copied download)."""
    name = getattr(e, 'filename', None)
    name = Path(str(name)).name if name else ''
    if isinstance(e, FileNotFoundError):
        return f'File not found{": " + name if name else ""}. It may have been moved or deleted — refresh the lists and pick it again.'
    if isinstance(e, PermissionError):
        return f'Cannot access {name or "the file"}: it is in use by another program or read-only.'
    if isinstance(e, (_SafetensorError, json.JSONDecodeError, struct.error, UnicodeDecodeError)):
        return ('This file is not a valid or complete safetensors file (damaged or half-copied download?). '
                f'Details: {str(e)[:160]}')
    return None


class MBSlider(gr.Slider):
    """A slider that survives an emptied number box. Gradio sends None when the user clears the little number field
    next to a slider, and its own preprocess then crashes before our handler runs (seen in the logs as
    "Expected a float, but the value passed was None"). Here an empty box simply means the slider's starting value."""

    def get_block_name(self) -> str:
        return 'slider'            # use Gradio's own slider front-end (a subclass would otherwise be looked up as a custom component)

    def preprocess(self, payload):
        if payload is None:
            payload = self.value if isinstance(self.value, (int, float)) else self.minimum
        return super().preprocess(payload)


def _format_error(e: BaseException) -> str:
    """Expected, typed errors (resource guards, cancellation, plain validation, file problems)
    show just a short message; anything else shows the full traceback — and is
    also written to logs/app.log — so real bugs stay diagnosable.

    Reads the traceback off the exception object (not traceback.format_exc()),
    which returns the useless 'NoneType: None' for exceptions handed back from
    a worker thread."""
    if isinstance(e, guards.OperationCancelled):
        return f'⏹ Cancelled — {e}'
    short = _short_file_error(e)               # first: JSONDecodeError / UnicodeDecodeError are ValueErrors too
    if short:
        return f'⚠ {short}'
    if isinstance(e, (guards.InsufficientResourceError, guards.GpuOutOfMemoryError, ValueError)):
        return f'⚠ {_scrub(e)}'
    tb = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
    logger.error('unexpected error:\n%s', tb)
    return _scrub(tb)


def _as_int(value, default: int = 0) -> int:
    """int() that never raises: an empty box, NaN or infinity gives the default."""
    try:
        f = float(value)
        return int(f) if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _as_float(value, default: float) -> float:
    """gr.Number / Slider give None when the box is empty."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _output_name(out_name, default: str) -> str:
    nm = guards.safe_filename(out_name, default)
    if not nm.lower().endswith('.safetensors'):
        nm += '.safetensors'
    return nm


def _job_stream(job_name: str, target, cancel_token):
    """Run `target` as a background job; yield (log_text, progress, finished, error)."""
    log_box = ''
    for state in engine.run_with_live_log(target, job_name=job_name, cancel_token=cancel_token):
        log_box = _scrub('\n'.join(state['logs']))
        if state['done']:
            yield log_box, state['progress'], True, state.get('error')
            return
        yield log_box, state['progress'], False, None


def cancel_running_job() -> str:
    """Cancel whatever heavy job is running, even one started from a tab that
    has since been closed or reloaded."""
    if guards.JOB_LOCK.cancel_current():
        return 'Cancel requested — the job stops at its next safe checkpoint.'
    return 'No cancellable job is running.'



# ─────────────────────────────────────────────────────────────────────────
# UI adapters — turn each job handler's plain output into the redesigned UI:
# a caption + animated progress bar, button labels, and toast notifications.
# The handlers themselves stay simple and unit-testable.
# ─────────────────────────────────────────────────────────────────────────
def _toast(kind: str, message: str) -> None:
    try:
        {'info': gr.Info, 'warn': gr.Warning}[kind](message)
    except Exception:
        pass   # a toast is a nicety; never let it break a job


def _is_running(btn) -> bool:
    return isinstance(btn, dict) and btn.get('interactive') is False


def _success_line(log: str) -> str:
    """The job's own '✓ …' completion line (the last log line is often an internal summary)."""
    for line in reversed((log or '').splitlines()):
        if line.strip().startswith('✓'):
            return ui.last_meaningful_line(line)
    return ''


def _job_caption(log: str, pct, running: bool):
    """-> (state, caption) for ui.progress_html."""
    caption = ui.last_meaningful_line(log)
    if running:
        return 'running', caption or 'Starting…'
    if caption.startswith('⏹'):
        return 'notice', caption
    try:
        finished_ok = float(pct) >= 100
    except (TypeError, ValueError):
        finished_ok = False
    if finished_ok:
        return 'done', _success_line(log) or 'Done'
    multi = '\n' in (log or '').strip()
    return ('error' if (multi or ui.classify_log(log) == 'error') else 'notice'), caption


def _progress_adapter(prog_idx: int, log_idx: int, btn_idx: int, run_label: str, idle_label: str):
    """Wrap a generator handler yielding (…, log, …, pct, …, button_update) so its
    numeric progress slot becomes progress HTML and its button gets a live label."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for out in fn(*args, **kwargs):
                out = list(out)
                log = out[log_idx] if isinstance(out[log_idx], str) else ''
                btn = out[btn_idx]
                running = _is_running(btn)
                state, caption = _job_caption(log, out[prog_idx], running)
                out[prog_idx] = ui.progress_html(out[prog_idx] if state != 'done' else 100, caption, state)
                if running:
                    out[btn_idx] = dict(btn, value=run_label)
                elif isinstance(btn, dict) and btn.get('interactive') is True:
                    out[btn_idx] = dict(btn, value=idle_label)
                if not running:
                    if state == 'done':
                        _toast('info', caption.lstrip('✓ ').strip() or 'Done')
                        warn = next((ln.strip() for ln in reversed(log.splitlines()) if ln.strip().startswith('⚠')), '')
                        if warn:                       # e.g. LoRA modules that did not match the checkpoint
                            _toast('warn', ui.last_meaningful_line(warn, 600))
                    elif state in ('error', 'notice'):
                        _toast('warn', caption)
                yield tuple(out)
        return wrapper
    return deco


def _load_adapter(fn):
    """do_load_checkpoint yields (session, log, token, gen_btn); append the model-status pill."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for session, log, token, btn in fn(*args, **kwargs):
            caption = ui.last_meaningful_line(log if isinstance(log, str) else '')
            if token is not None and _is_running(btn):
                pill = ui.model_status_html(caption or 'Loading…', 'busy')
            elif caption.startswith('✓'):
                pill = ui.model_status_html(caption.lstrip('✓ ').strip(), 'ok')
                _toast('info', 'Model loaded')
            elif caption:
                pill = ui.model_status_html(caption, 'error')
                _toast('warn', caption)
            else:
                pill = ui.model_status_html()
            yield session, log, token, btn, pill
    return wrapper


def _preview_b64(img, max_px: int = 256) -> str:
    """A tiny JPEG (base64) of a live preview. It is shown heavily blurred, so detail is wasted — keep it small."""
    try:
        import base64
        import io
        im = img.convert('RGB')
        im.thumbnail((max_px, max_px))
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=60)
        return base64.b64encode(buf.getvalue()).decode('ascii')
    except Exception:
        return ''


def _gen_adapter(fn):
    """do_generate yields (gallery, log, token, progress, btn). While running, ``progress`` is a tuple
    (pct, preview_b64, width, height) and becomes the blurred live stage with a centred percentage (no bar);
    otherwise it is a number and becomes a one-line caption. The button is labelled here."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for gallery, log, token, prog, btn in fn(*args, **kwargs):
            log_s = log if isinstance(log, str) else ''
            running = _is_running(btn)
            pct = prog[0] if isinstance(prog, tuple) else prog
            state, caption = _job_caption(log_s, pct, running)
            if running:
                btn = dict(btn, value='Generating…')
            elif isinstance(btn, dict) and btn.get('interactive') is True:
                btn = dict(btn, value='Generate')
            if not running:
                if state == 'done':
                    _toast('info', caption.lstrip('✓ ').strip() or 'Done')
                elif state in ('error', 'notice'):
                    _toast('warn', caption)
            if running:
                p, b64, w, h = prog if isinstance(prog, tuple) else (prog, '', 512, 512)
                out = ui.gen_stage_html(p, b64, w, h)
            else:
                out = ui.progress_html(pct, caption, state, bar=False)
            yield gallery, log, token, out, btn
    return wrapper


FORCE_AFTER_S = 6.0


def stop_job() -> None:
    """First press: ask the running job to stop at its next safe point. If it is still running several
    seconds later (e.g. stuck in a network call that cannot be interrupted), the next press frees the
    app by force — the stuck task is abandoned."""
    lock = guards.JOB_LOCK
    pending = lock.cancel_pending_seconds()
    if lock.busy and pending is not None and pending >= FORCE_AFTER_S:
        if lock.force_release():
            logger.warning('job lock force-released after the running job ignored Stop')
            _toast('warn', 'The task did not respond to Stop, so it was abandoned and the app is free again. '
                           'If memory looks stuck, restart the app.')
            return
    msg = cancel_running_job()
    _toast('info' if 'requested' in msg else 'warn', msg)


def _auto_out(folder: Path, out_name, auto_stem: str) -> Path:
    """An explicit filename is honoured (and safely overwritten); a blank one gets a
    descriptive, never-colliding name such as 'modelA__modelB (1).safetensors'."""
    if (out_name or '').strip():
        return folder / _output_name(out_name, auto_stem + '.safetensors')
    return guards.unique_path(folder, _output_name(auto_stem, 'output.safetensors'))


def on_method_change(method_label):
    """Show only the controls that apply to the chosen merge method."""
    mode = engine.METHOD_LABEL_TO_MODE[method_label]
    needs_c = mode in (1, 4, 5)
    c_optional = mode == 8                      # TIES: a second fine-tune is welcome but not required
    uses_beta = mode in engine.RATIO_MODES
    beta_label = {4: 'β  Second blend strength', 5: 'β  Second blend strength',
                  8: 'β  Trim — fraction of the smallest changes dropped'}.get(mode, 'β  Drop rate')
    c_label = ('Model C (optional — a second fine-tune of A to combine with B)' if c_optional
               else 'Model C (required for this method)')
    return (
        gr.update(visible=needs_c or c_optional, label=c_label),
        gr.update(visible=uses_beta, label=beta_label),
        gr.update(visible=mode in (6, 7)),
        ui.method_help_html(mode),
        gr.update(visible=mode in (0, 1, 2, 3)),
        gr.update(visible=mode in engine.RATIO_MODES),
    )


def preserve_norm_visibility(method_label):
    return gr.update(visible=engine.METHOD_LABEL_TO_MODE.get(method_label) in engine.PRESERVE_NORM_MODES)


def render_bw(text: str) -> str:
    vec, err = engine.parse_bw(text or '')
    return ui.block_weights_html(vec, '' if vec is not None else (err or 'Enter 20 comma-separated values.'))


# Plain-language targets for the layer-rule editor.  Each maps to one or two
# checkpoint namespaces; the raw editor remains available for specialists.
LAYER_TARGETS = {
    'Early structure — input blocks': ['model.diffusion_model.input_blocks.*'],
    'Main composition — middle block': ['model.diffusion_model.middle_block.*'],
    'Fine detail — output blocks': ['model.diffusion_model.output_blocks.*'],
    'Prompt understanding — text encoder': ['cond_stage_model.*', 'conditioner.*'],
    'Colour and decoding — VAE': ['first_stage_model.*'],
    'Whole image model — UNet': ['model.diffusion_model.*'],
}


def add_easy_layer_target(existing: str, target: str, strength) -> str:
    """Append friendly editor selection as regular, inspectable layer rules."""
    patterns = LAYER_TARGETS.get(target)
    if not patterns:
        return existing or ''
    value = _as_float(strength, 1.0)
    lines = [f'{pattern} = {value:g}' for pattern in patterns]
    prefix = (existing or '').rstrip()
    return (prefix + ('\n' if prefix else '') + '\n'.join(lines)).strip()


def library_view() -> str:
    def rows(folder: Path, limit=None):
        items = []
        try:
            for f in folder.iterdir():
                if f.is_file() and not f.name.startswith('.') and f.name != 'README.md':
                    try:
                        items.append((f.name, f.stat().st_size, f.stat().st_mtime))
                    except OSError:
                        pass
        except OSError:
            pass
        items.sort(key=lambda t: t[2], reverse=True)          # newest first
        total = len(items)
        return [(n, sz) for n, sz, _ in (items[:limit] if limit else items)], total
    secs = []
    for area, title, hint, folder, limit in (
            ('ckpt', 'Checkpoints', 'Nothing here yet — upload a .safetensors checkpoint.', CHECKPOINTS_DIR, None),
            ('lora', 'LoRAs', 'No LoRAs yet.', LORAS_DIR, None),
            ('vae', 'VAEs', 'No VAEs yet.', VAE_DIR, None),
            ('te', 'Text encoders', 'For Z-Image, Krea 2 and Anima generation.', TEXT_ENCODERS_DIR, None),
            ('other', 'Other downloads', 'Files from the Download hub that are not a checkpoint, LoRA or VAE.', OTHER_DIR, None),
            ('merge', 'Your merges', 'Merged and baked results will appear here.', OUTPUT_CKPT_DIR, None),
            ('quant', 'Quantized archives', 'FP8 scaled / NVFP4 / INT4 / INT8 archives; restore before using as a checkpoint.', QUANTIZED_DIR, None),
            ('img', 'Generated images', 'Images you generate are saved here.', OUTPUT_IMAGES_DIR, 12)):
        r, total = rows(folder, limit)
        secs.append((title, hint, r, total, area))
    html_out = ui.library_html(secs)
    extras = ui.pill_list_html('Text-encoder folders', engine.list_local_dirs(TEXT_ENCODERS_DIR),
                               'Folders of sharded text-encoder files (see the README in the folder).')
    return html_out + f'<div class="mb-lib" style="margin-top:22px">{extras}</div>'


# ── Library: delete files ─────────────────────────────────────────────────
# Only these folders, only plain files directly inside them, and only names the server itself lists. The browser sends
# "area|file name"; it is never trusted as a path.
LIB_AREAS = {
    'ckpt': ('Checkpoints', CHECKPOINTS_DIR), 'lora': ('LoRAs', LORAS_DIR), 'vae': ('VAEs', VAE_DIR),
    'te': ('Text encoders', TEXT_ENCODERS_DIR), 'other': ('Other downloads', OTHER_DIR),
    'merge': ('Your merges', OUTPUT_CKPT_DIR), 'quant': ('Quantized archives', QUANTIZED_DIR),
    'img': ('Generated images', OUTPUT_IMAGES_DIR),
}
LIB_DELETE_LIST_LIMIT = 300


def _lib_files(folder: Path) -> list:
    out = []
    try:
        for f in folder.iterdir():
            try:
                if f.is_file() and not f.is_symlink() and not f.name.startswith('.') and f.name != 'README.md':
                    st = f.stat()
                    out.append((f.name, st.st_size, st.st_mtime))
            except OSError:
                pass
    except OSError:
        pass
    out.sort(key=lambda t: t[2], reverse=True)
    return out


def lib_delete_choices() -> list:
    """[(label, 'area|name'), ...] for the delete picker, newest first inside each area."""
    ch = []
    for key, (title, folder) in LIB_AREAS.items():
        for n, sz, _ in _lib_files(folder)[:LIB_DELETE_LIST_LIMIT]:
            ch.append((f'{title}  ›  {n}  ({ui.fmt_size(sz)})', f'{key}|{n}'))
    return ch


def _resolve_lib_item(value) -> Optional[Path]:
    """'area|name' -> the real file path, or None unless it is a plain file that sits directly in that area's folder."""
    try:
        key, name = str(value).split('|', 1)
        area = LIB_AREAS.get(key)
        if not area or not name or name != Path(name).name or name.startswith('.') or name == 'README.md':
            return None
        folder = area[1].resolve()
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != folder:
            return None
        return path
    except Exception:
        return None


def lib_delete_notice(kind: str, text: str) -> str:
    return f'<div class="mb-notice mb-notice-{"ok" if kind == "ok" else "bad"}">{html.escape(text)}</div>'


def delete_library_files(selected, confirmed):
    """-> (library html, notice html, picker update). Does nothing unless the in-app dialog was confirmed."""
    if str(confirmed).strip().lower() != 'yes':
        return gr.skip(), gr.skip(), gr.skip()
    picks = list(selected or [])
    if not picks:
        return gr.skip(), lib_delete_notice('bad', 'Choose at least one file first.'), gr.skip()
    if guards.JOB_LOCK.busy:
        return gr.skip(), lib_delete_notice('bad', 'A job is running. Wait for it to finish (or press Stop) before deleting files.'), gr.skip()
    deleted, freed, failed = 0, 0, []
    for v in picks[:500]:
        path = _resolve_lib_item(v)
        if path is None:
            failed.append(str(v).split('|', 1)[-1] + ' (not found)')
            continue
        try:
            size = path.stat().st_size
            path.unlink()
            deleted += 1
            freed += size
            logger.info('library: deleted %s', path)
        except PermissionError:
            failed.append(path.name + ' (in use by another program or the loaded model)')
        except OSError as e:
            failed.append(f'{path.name} ({e.strerror or e})')
    parts = []
    if deleted:
        parts.append(f'Deleted {deleted} file{"s" if deleted != 1 else ""} and freed {ui.fmt_size(freed)}.')
        _toast('info', parts[0])
    if failed:
        parts.append('Could not delete: ' + '; '.join(failed[:4]) + (f' and {len(failed) - 4} more' if len(failed) > 4 else '') + '.')
    return library_view(), lib_delete_notice('ok' if deleted and not failed else 'bad', ' '.join(parts)), gr.update(choices=lib_delete_choices(), value=[])


def delete_one_library_file(value):
    """The bin icon on a Library row (the browser has already asked for the one-time permission)."""
    if not str(value or '').strip():
        return gr.skip(), gr.skip(), gr.skip()
    return delete_library_files([str(value)], 'yes')


# ── Library: download hub (v3.0) ─────────────────────────────────────────
HUB_DESTINATIONS = {
    'Auto-detect (recommended)': '', 'Checkpoint': 'ckpt', 'LoRA': 'lora', 'VAE': 'vae',
    'Text encoder': 'te', 'Something else': 'other',
}
HUB_AREA_NAMES = {'ckpt': 'Checkpoints', 'lora': 'LoRAs', 'vae': 'VAEs', 'te': 'Text encoders',
                  'other': 'Other downloads',
                  'quant': 'Quantized archives'}


def _hub_folders() -> dict:
    return {'ckpt': CHECKPOINTS_DIR, 'lora': LORAS_DIR, 'vae': VAE_DIR, 'te': TEXT_ENCODERS_DIR, 'other': OTHER_DIR,
            'quant': QUANTIZED_DIR}


def _hub_classify(path: Path) -> str:
    """Nothing told us what the file is: look at its tensor names."""
    dest = _classify_upload(path)
    return next((area for area, folder in _hub_folders().items() if folder == dest), 'ckpt')


def hub_keys_status() -> str:
    keys = downloader.load_keys(DATA_DIR)

    def one(name, value):
        return f'<b>{name}:</b> ' + (f'saved (ends in {html.escape(value[-4:])})' if value else 'not saved')
    return f'<div class="mb-muted">{one("Civitai key", keys.civitai)}<br>{one("Hugging Face token", keys.hf)}</div>'


def hub_save_keys(civitai_key, hf_key):
    """-> (status, civitai box, hf box, notice). The boxes are emptied: a key is never sent back to the browser."""
    try:
        if not str(civitai_key or '').strip() and not str(hf_key or '').strip():
            return gr.skip(), gr.skip(), gr.skip(), lib_delete_notice('bad', 'Type a key first.')
        downloader.save_keys(DATA_DIR, civitai_key, hf_key)
    except (downloader.DownloadError, OSError) as e:
        msg = str(e) if isinstance(e, downloader.DownloadError) else 'Could not write the key file.'
        return gr.skip(), gr.skip(), gr.skip(), lib_delete_notice('bad', msg)
    return hub_keys_status(), '', '', lib_delete_notice('ok', 'Saved on this computer.')


def hub_forget_keys():
    downloader.forget_keys(DATA_DIR)
    return hub_keys_status(), '', '', lib_delete_notice('ok', 'Saved keys deleted.')


def hub_download(link, save_to, civitai_key, hf_key):
    """Generator -> (progress html, notice html). Typed keys win over saved ones."""
    shown = ('', 0.0)
    try:
        saved = downloader.load_keys(DATA_DIR)
        keys = downloader.Keys(downloader.clean_key(civitai_key) or saved.civitai,
                               downloader.clean_key(hf_key) or saved.hf)
        notes = []
        for ev in downloader.download(link, DATA_DIR, _hub_folders(), keys, HUB_DESTINATIONS.get(save_to, ''),
                                      classify=_hub_classify):
            if ev['stage'] == 'info':
                notes.append(ev['text'])
                yield ui.progress_html(shown[1], ev['text'], 'running'), ''
            elif ev['stage'] == 'progress':
                done, total, speed = ev['done'], ev['total'], ev['speed']
                text = f'{ev["name"]} · {ui.fmt_size(done)}' + (f' of {ui.fmt_size(total)}' if total else '')
                text += f' · {ui.fmt_size(speed)}/s'
                if total and speed > 0:
                    left = int((total - done) / speed)
                    text += f' · {left // 60}m {left % 60:02d}s left'
                shown = (ev['name'], done * 100.0 / total if total else 0.0)
                yield ui.progress_html(shown[1], text, 'running'), ''
            else:
                path, where = ev['path'], HUB_AREA_NAMES.get(ev['area'], ev['area'])
                if ev['already']:
                    msg = f'{path.name} is already in {where}, so nothing was downloaded.'
                else:
                    msg = f'Downloaded {path.name} ({ui.fmt_size(ev["size"])}) to {where}.'
                    if ev.get('verified'):
                        msg += ' Checksum matches.'
                    if ev.get('pickle'):
                        msg += ' Note: this format can run code when loaded. Use it only if you trust the source.'
                logger.info('download hub: %s -> %s', path.name, where)
                _toast('info', f'{path.name} is in your library')
                yield ui.progress_html(100, path.name, 'done'), lib_delete_notice('ok', msg)
    except guards.OperationCancelled:
        yield '', lib_delete_notice('bad', 'Stopped. The part already downloaded is kept: press Download with the '
                                           'same link to carry on.')
    except (downloader.DownloadError, guards.InsufficientResourceError) as e:
        _toast('warn', str(e))
        yield '', lib_delete_notice('bad', str(e))
    except OSError as e:
        logger.warning('download hub: %s', type(e).__name__)
        yield '', lib_delete_notice('bad', f'Could not write the file: {e.strerror or type(e).__name__}.')


def hub_stop():
    return lib_delete_notice('ok', 'Stopping…') if downloader.cancel_current() else \
        lib_delete_notice('bad', 'Nothing is downloading.')


def hub_discard():
    try:
        files, size = downloader.discard_partials(DATA_DIR)
    except (downloader.DownloadError, OSError) as e:
        return lib_delete_notice('bad', str(e))
    if not files:
        return lib_delete_notice('ok', 'There are no unfinished downloads.')
    return lib_delete_notice('ok', f'Removed {files} unfinished download{"s" if files != 1 else ""} '
                                   f'({ui.fmt_size(size)}).')


def status_tick(last_html):
    """Timer tick: only send the header chips to the browser when they actually changed (no flicker,
    no pointless re-render every second)."""
    now = ui.status_chips_html()
    if now == last_html:
        return gr.skip(), last_html
    return now, now


def stop_and_status():
    stop_job()
    return ui.status_chips_html()


# ── Quit: terminate the whole app process ─────────────────────────────────
# "Stop" cancels a job at a safe point; a job stuck in an uninterruptible call can only be abandoned
# (Python cannot kill a thread). "Quit" ends the process itself, which frees all RAM / VRAM for certain.
# Quitting is a denial-of-service lever, so on an app reachable from other machines without a login it is
# refused (MODEL_BREEDER_ALLOW_QUIT=1 overrides). main() fills in the policy; the safe default is "local only".
_QUIT_POLICY = {'exposed': True, 'auth': False}
QUIT_DELAY_S = 1.0
_LOOPBACK = ('127.0.0.1', '::1', 'localhost')


def quit_allowed(client_host) -> tuple:
    """(allowed, reason). Pure, so the policy is unit-tested."""
    if os.environ.get('MODEL_BREEDER_ALLOW_QUIT', '').strip().lower() in ('1', 'true', 'yes'):
        return True, ''
    if _QUIT_POLICY.get('auth') or LOCK.enabled:       # a request that got this far has unlocked the app
        return True, ''
    if not _QUIT_POLICY.get('exposed') and (client_host in _LOOPBACK or client_host is None):
        return True, ''
    return False, ('Quit is disabled because this app is reachable from other machines without a login. '
                   'Start it with --auth user:password (or set MODEL_BREEDER_ALLOW_QUIT=1), or stop it from '
                   'the terminal / Colab cell instead.')


def _terminate_process() -> None:
    """Flush logs, free the GPU, then end the process. os._exit because a worker thread stuck in a native
    call would otherwise keep the interpreter alive."""
    try:
        guards.release_gpu_memory()
    except Exception:
        pass
    try:
        devicecare.CARE.ledger.flush(devicecare.CARE.prefs)     # os._exit skips atexit: keep the write log current
    except Exception:
        pass
    try:
        logging.shutdown()
    except Exception:
        pass
    os._exit(0)


def quit_app(confirmed, request: gr.Request = None):
    """Returns (status chips html, header timer update). Ends the process shortly after the reply is sent."""
    if str(confirmed).strip().lower() not in ('true', '1', 'yes'):
        return gr.skip(), gr.skip()                      # the confirmation dialog was cancelled
    host = getattr(getattr(request, 'client', None), 'host', None)
    ok, why = quit_allowed(host)
    if not ok:
        _toast('warn', why)
        return gr.skip(), gr.skip()
    logger.warning('Quit requested from the UI — cancelling any job and exiting')
    try:
        guards.JOB_LOCK.cancel_current()
    except Exception:
        pass
    t = threading.Timer(QUIT_DELAY_S, _terminate_process)
    t.daemon = True
    t.start()
    done = ('<div class="mb-chips"><span class="mb-chip"><i class="mb-dot mb-dot-error"></i>'
            'Model Breeder has stopped — you can close this tab</span></div>')
    return done, gr.Timer(active=False)

# ─────────────────────────────────────────────────────────────────────────
# Tab: Checkpoint x Checkpoint Merger
# ─────────────────────────────────────────────────────────────────────────
def merge_ui_recipe_change(recipe_name):
    # 'Custom' leaves whatever the user typed untouched instead of resetting it to all 1s.
    if recipe_name == engine._CUSTOM or recipe_name not in engine.CKPT_RECIPES:
        return gr.skip()
    return engine.CKPT_RECIPES[recipe_name]


@_progress_adapter(prog_idx=1, log_idx=0, btn_idx=3, run_label='Merging…', idle_label='Merge')
def do_merge(model_a, model_b, model_c, method_label, alpha, beta,
             bw_text, pred_a, pred_b, vae_choice, out_name, fp16,
             use_alpha_ratio, alpha_ratio_text, use_beta_ratio, beta_ratio_text, dare_seed,
             scan_inputs=True, layer_rules_text='', preserve_norm=False, run_health=True, _holder=None):
    """Yields (log, progress, cancel_token_state, button_update). `_holder` (internal) receives the health-report
    markdown and the output file name for the UI wrapper."""
    log_box = ''
    holder = _holder if _holder is not None else {}
    try:
        if not model_a or not model_b:
            yield 'Select both Model A and Model B first.', 0, None, gr.update()
            return
        if model_a == model_b:
            yield 'Model A and Model B must be different files.', 0, None, gr.update()
            return
        if method_label not in engine.METHOD_LABEL_TO_MODE:
            raise ValueError('Choose a merge method first.')
        mode = engine.METHOD_LABEL_TO_MODE[method_label]
        pa, pb = guards.safe_child(CHECKPOINTS_DIR, model_a), guards.safe_child(CHECKPOINTS_DIR, model_b)
        pc = guards.safe_child(CHECKPOINTS_DIR, model_c) if model_c and model_c != '(none)' else None
        if mode == 1 and pc is None:
            yield 'Add Difference requires Model C.', 0, None, gr.update()
            return
        if mode in (4, 5) and pc is None:
            name = 'Sum Twice' if mode == 4 else 'Triple Sum'
            yield f'{name} requires Model C.', 0, None, gr.update()
            return

        alpha, beta = _as_float(alpha, 0.5), _as_float(beta, 0.2)
        bw_vec, err = engine.parse_bw(bw_text or '')
        if err and mode not in engine.RATIO_MODES:
            yield f'Block weights error: {err}', 0, None, gr.update()
            return
        if bw_vec is None:
            bw_vec = [1.0] * 20
        layer_rules, err = engine.parse_layer_rules(layer_rules_text)
        if err:
            yield f'Layer rules error: {err}', 0, None, gr.update()
            return

        alpha_ratio_vec = beta_ratio_vec = None
        if mode in engine.RATIO_MODES:
            if use_alpha_ratio:
                alpha_ratio_vec, err = engine.parse_ratio(alpha_ratio_text or '')
                if err:
                    yield f'Alpha block-ratio error: {err}', 0, None, gr.update()
                    return
            else:
                alpha_ratio_vec = [alpha] * 20
            if mode in (4, 5) and use_beta_ratio:
                beta_ratio_vec, err = engine.parse_ratio(beta_ratio_text or '')
                if err:
                    yield f'Beta block-ratio error: {err}', 0, None, gr.update()
                    return
            else:
                beta_ratio_vec = [beta] * 20
            if mode in engine.DROP_MODES and beta >= 0.98:
                yield ('Trim (Beta) must be below 1.0.' if mode == 8 else 'Droprate (Beta) must be below 1.0.'), 0, None, gr.update()
                return

        vae_path = guards.safe_child(VAE_DIR, vae_choice) if vae_choice and vae_choice != '(none)' else None
        out_path = _auto_out(OUTPUT_CKPT_DIR, out_name, f'{pa.stem[:28]}__{pb.stem[:28]}')
        cancel_token = guards.CancelToken()

        def _target(progress_cb, log_cb):
            stats = engine.merge_checkpoints(
                pa, pb, pc, alpha, mode, out_path, bool(fp16), vae_path, bw_vec,
                progress_cb, log_cb, base_pred=pred_a, merge_pred=pred_b,
                beta=beta, alpha_ratio_vec=alpha_ratio_vec, beta_ratio_vec=beta_ratio_vec,
                dare_seed=_as_int(dare_seed, 0), cancel_token=cancel_token,
                preflight=bool(scan_inputs), layer_rules=layer_rules,
                preserve_norm_opt=bool(preserve_norm))
            holder['out'] = out_path.name                    # the merge is saved: tell the Generate tab about it
            if run_health:
                try:
                    log_cb('Checking the merged file against its parents…')
                    report = engine.health_report(out_path, pa, pb, lambda _p: None, log_cb, cancel_token=cancel_token)
                    holder['md'] = engine.format_health_markdown(report)
                    if report['flagged'] or report['zeroed']:
                        log_cb(f"⚠ Health check flagged {report['flagged']} block(s)"
                               + (f" and {len(report['zeroed'])} zeroed tensor(s)" if report['zeroed'] else '')
                               + ' — see “Merge health report”.')
                except guards.OperationCancelled:
                    log_cb('Health check skipped (cancelled) — the merged file is already saved.')
                except Exception as exc:                     # the merge succeeded; never fail it over a report
                    log_cb(f'⚠ Health check could not run: {exc}')
            return stats

        yield log_box, 0, cancel_token, gr.update(interactive=False)
        for log_box, prog, finished, error in _job_stream('Checkpoint merge', _target, cancel_token):
            if finished:
                if error:
                    yield (log_box + '\n' + _format_error(error)), 0, None, gr.update(interactive=True)
                else:
                    yield log_box, 100, None, gr.update(interactive=True)
                return
            yield log_box, prog, cancel_token, gr.update(interactive=False)
    except Exception as e:
        yield log_box + '\n' + _format_error(e), 0, None, gr.update(interactive=True)


def do_merge_ui(*args):
    """The registered merge handler: do_merge plus two extra outputs — the health-report markdown and the name
    of the saved file (used to pre-fill the Generate tab's comparison). Both are cleared when a merge starts."""
    holder = {}
    first = True
    for out in do_merge(*args, _holder=holder):
        if first:
            first, extra = False, ('', '')
        else:
            extra = (holder.pop('md', gr.skip()), holder.pop('out', gr.skip()))
        yield (*out, *extra)


# ── A-vs-B difference map → suggested block weights ───────────────────────
def _diff_view(blocks, strength):
    suggestion = engine.suggest_block_weights(blocks, _as_float(strength, 0.6))
    return ui.difference_map_html(blocks, suggestion), ','.join(f'{w:g}' for w in suggestion)


def do_analyze(model_a, model_b, strength):
    """Yields (map html, blocks state, suggestion text state, analyse button, apply button)."""
    def _fail(msg):
        return ui.difference_map_html(None, error=msg), None, '', gr.update(interactive=True, value='Analyse A vs B'), gr.update(visible=False)
    if not model_a or not model_b:
        yield _fail('Select Model A and Model B first.')
        return
    if model_a == model_b:
        yield _fail('Model A and Model B must be different files.')
        return
    try:
        pa, pb = guards.safe_child(CHECKPOINTS_DIR, model_a), guards.safe_child(CHECKPOINTS_DIR, model_b)
    except Exception as e:
        yield _fail(_format_error(e))
        return
    token = guards.CancelToken()

    def _target(progress_cb, log_cb):
        return engine.analyze_difference(pa, pb, progress_cb, log_cb, cancel_token=token)

    yield (ui.progress_html(0, 'Comparing the two models…', 'running'), gr.skip(), gr.skip(),
           gr.update(interactive=False, value='Analysing…'), gr.update(visible=False))
    try:
        for state in engine.run_with_live_log(_target, 'Difference analysis', cancel_token=token):
            if state['done']:
                if state['error'] is not None:
                    yield _fail(_format_error(state['error']))
                else:
                    blocks = state['result']['blocks']
                    html_out, text = _diff_view(blocks, strength)
                    yield (html_out, blocks, text, gr.update(interactive=True, value='Analyse A vs B'),
                           gr.update(visible=bool(any(blocks))))
                return
            caption = ui.last_meaningful_line('\n'.join(state['logs'])) or 'Comparing the two models…'
            yield (ui.progress_html(state['progress'], caption, 'running'), gr.skip(), gr.skip(),
                   gr.update(interactive=False, value='Analysing…'), gr.update(visible=False))
    except Exception as e:
        yield _fail(_format_error(e))


def refresh_suggestion(blocks, strength):
    if not blocks:
        return gr.skip(), gr.skip()
    return _diff_view(blocks, strength)


def apply_suggestion(text):
    return (text, engine._CUSTOM) if text else (gr.skip(), gr.skip())


# ── Reuse the recipe stored inside a merged file ──────────────────────────
RECIPE_OUTPUTS = 16


def load_recipe(choice):
    """-> 16 updates: A, B, C, method, alpha, beta, block weights, layer rules, α-ratio on/text, β-ratio on/text,
    seed, preserve-norm, VAE, and a notice. Unreadable or missing parts are skipped and named in the notice."""
    skip = [gr.skip()] * (RECIPE_OUTPUTS - 1)

    def _notice(msg, ok=False):
        return f'<div class="mb-help">{msg}</div>' if ok else f'<div class="mb-bw mb-bw-error">{msg}</div>'
    if not choice:
        return (*skip, _notice('Pick a merged file first.'))
    try:
        path = _resolve_meta_choice(choice)
        meta = engine.read_metadata(path)
    except Exception as e:
        return (*skip, _notice(html.escape(_format_error(e))))
    if 'error' in meta:
        return (*skip, _notice(html.escape(meta['error'])))
    rec = engine.recipe_from_metadata(meta)
    notes = list(rec.get('notes', []))
    if rec.get('method_label') is None and len(rec) <= 2:         # nothing usable (foreign file)
        return (*skip, _notice(html.escape(' '.join(notes) or 'No recipe found in this file.')))
    have_ckpts = set(engine.list_checkpoints(CHECKPOINTS_DIR) or [])
    have_vaes = set(engine.list_vaes(VAE_DIR) or [])

    def _model(key, label, none_ok=False):
        name = rec.get(key)
        if name is None:
            return gr.update(value='(none)') if none_ok else gr.skip()
        if name in have_ckpts:
            return gr.update(value=name)
        notes.append(f'{label} “{name}” is not in input/checkpoints — choose it yourself.')
        return gr.skip()

    def _unit(key, label):
        if key not in rec:
            return gr.skip()
        v = rec[key]
        if not 0.0 <= v <= 1.0:
            notes.append(f'{label} was {v:g}, outside the slider range — set to {min(max(v, 0.0), 1.0):g}.')
        return gr.update(value=min(max(v, 0.0), 1.0))
    vae = rec.get('vae')
    if vae and vae not in have_vaes:
        notes.append(f'VAE “{vae}” is not in input/vae — choose it yourself.')
        vae_upd = gr.skip()
    else:
        vae_upd = gr.update(value=vae or '(none)')
    out = (
        _model('model_a', 'Model A'), _model('model_b', 'Model B'), _model('model_c', 'Model C', none_ok=True),
        gr.update(value=rec['method_label']) if 'method_label' in rec else gr.skip(),
        _unit('alpha', 'α'), _unit('beta', 'β'),
        gr.update(value=rec['bw_text']) if 'bw_text' in rec else gr.skip(),
        gr.update(value=rec.get('layer_rules_text', '')),
        gr.update(value=bool(rec.get('use_alpha_ratio'))), gr.update(value=rec.get('alpha_ratio_text', '1')),
        gr.update(value=bool(rec.get('use_beta_ratio'))), gr.update(value=rec.get('beta_ratio_text', '1')),
        gr.update(value=rec['dare_seed']) if 'dare_seed' in rec else gr.skip(),
        gr.update(value=bool(rec.get('preserve_norm'))),
        vae_upd,
    )
    msg = f'Loaded the recipe from <b>{html.escape(Path(str(path)).name)}</b>. Review it, then press Merge.'
    if notes:
        msg += '<br>' + '<br>'.join('• ' + html.escape(n) for n in notes)
    return (*out, _notice(msg, ok=True))


# ─────────────────────────────────────────────────────────────────────────
# Tab: Checkpoint + LoRA Merger
# ─────────────────────────────────────────────────────────────────────────
def lora_ui_recipe_change(recipe_name):
    if recipe_name == engine._CUSTOM or recipe_name not in engine.LORA_RECIPES:
        return gr.skip()
    return engine.LORA_RECIPES[recipe_name]


@_progress_adapter(prog_idx=1, log_idx=0, btn_idx=3, run_label='Baking…', idle_label='Bake into checkpoint')
def do_lora_bake(base_ckpt, lora1, w1, lora2, w2, lora3, w3, lora4, w4,
                 unet_w, te_w, bw_text, do_final_blend, blend_bw_text, out_name, fp16, layer_rules_text='',
                 resolve_clashes=False, run_check=False, _holder=None, extras=()):
    """Yields (log, progress, cancel_token_state, button_update). `_holder` (internal) receives the bake-check HTML."""
    import json
    holder = _holder if _holder is not None else {}
    log_box = ''
    try:
        if not base_ckpt:
            yield 'Select a base checkpoint first.', 0, None, gr.update()
            return
        base_p = guards.safe_child(CHECKPOINTS_DIR, base_ckpt)
        entries = [(lora1, w1), (lora2, w2), (lora3, w3), (lora4, w4),
                   *zip(list(extras)[0::2], list(extras)[1::2])]
        loras_wts = [(str(guards.safe_child(LORAS_DIR, name)), _as_float(w, 1.0))
                     for name, w in entries if name and name != '(none)']
        if not loras_wts:
            yield 'Select at least one LoRA.', 0, None, gr.update()
            return
        bw_vec, err = engine.parse_bw(bw_text or '')
        if err:
            yield f'Block weights error: {err}', 0, None, gr.update()
            return
        layer_rules, err = engine.parse_layer_rules(layer_rules_text)
        if err:
            yield f'Layer rules error: {err}', 0, None, gr.update()
            return
        blend_bw_vec = None
        if do_final_blend:
            blend_bw_vec, err = engine.parse_bw(blend_bw_text or '')
            if err:
                yield f'Final blend block weights error: {err}', 0, None, gr.update()
                return

        unet_w, te_w = _as_float(unet_w, 1.0), _as_float(te_w, 1.0)
        final_p = _auto_out(OUTPUT_CKPT_DIR, out_name, f'{base_p.stem[:36]}_lora')
        stage_out = guards.partial_path(final_p)   # hidden; also swept by purge_stale_partials()

        meta = {
            'creator': 'Model Breeder (Gradio Edition)',
            'tool': 'Checkpoint + LoRA Merger',
            'base_checkpoint': base_p.name,
            'unet_weight': f'{unet_w:.4f}', 'te_weight': f'{te_w:.4f}',
            'loras': '; '.join(f'{Path(p).name} (weight={w:.4f})' for p, w in loras_wts),
            'loras_json': json.dumps([{'name': Path(p).name, 'weight': round(w, 4)} for p, w in loras_wts]),
            'block_weights_json': json.dumps([round(w, 4) for w in bw_vec]),
            'final_blend_enabled': str(bool(do_final_blend)),
            'output_precision': 'F16' if fp16 else 'F32',
        }
        if layer_rules:                      # only recorded when used (same as for checkpoint merges)
            meta['layer_rules_json'] = json.dumps(layer_rules)
        if blend_bw_vec is not None:
            meta['blend_weights_json'] = json.dumps([round(w, 4) for w in blend_bw_vec])
        cancel_token = guards.CancelToken()

        def _target(progress_cb, log_cb):
            bake_entries = loras_wts
            if resolve_clashes and len(loras_wts) >= 2:
                log_cb('Checking the LoRAs against each other for clashes…')
                rep = engine.analyze_loras(base_p, [p for p, _w in loras_wts], lambda _p: None, log_cb,
                                           cancel_token=cancel_token)
                duck = engine.suggest_duck(rep, [w for _p, w in loras_wts])
                names = engine.names_for(rep)
                fixed = sorted({names[bi] for d in duck for bi, x in enumerate(d) if x < 1.0}, key=names.index)
                if fixed:
                    log_cb(f'Clash fix: turning the weaker LoRA down in {", ".join(fixed)}.')
                    bake_entries = [(p, w, d) for (p, w), d in zip(loras_wts, duck)]
                    meta['lora_clash_fix_json'] = json.dumps(duck)
                else:
                    log_cb('No clashes found — baking the LoRAs as they are.')
            try:
                engine.bake_lora_stage(base_p, bake_entries, bw_vec, stage_out, bool(fp16), progress_cb, log_cb,
                                       unet_w=unet_w, te_w=te_w,
                                       meta_extra=(None if do_final_blend else meta), cancel_token=cancel_token,
                                       layer_rules=layer_rules)
                if do_final_blend:
                    log_cb('Running final blend against original base...')
                    engine.blend_checkpoints(base_p, stage_out, blend_bw_vec, final_p, bool(fp16),
                                             progress_cb, log_cb, meta_extra=meta, cancel_token=cancel_token)
                else:
                    guards.replace_with_retry(stage_out, final_p)
            finally:
                guards.unlink_quiet(stage_out)   # no-op after a successful rename
            if run_check:
                try:
                    log_cb('Checking the baked file for overcooking…')
                    chk = engine.lora_bake_check(base_p, final_p, lambda _p: None, log_cb, cancel_token=cancel_token)
                    holder['check'] = ui.lora_check_html(chk)
                    if chk['level'] != 'ok':
                        log_cb(f"⚠ Bake check: {chk['level']} — {chk['advice'] or 'see the Bake check panel.'}")
                except guards.OperationCancelled:
                    log_cb('Bake check skipped (cancelled) — the baked file is already saved.')
                except Exception as exc:                 # the bake succeeded; never fail it over a report
                    log_cb(f'⚠ Bake check could not run: {exc}')
            try:
                log_cb(f'✓ Saved {final_p.name}  ({final_p.stat().st_size / 1e6:.0f} MB)')   # the engine only knows the temp name
            except OSError:
                pass

        yield log_box, 0, cancel_token, gr.update(interactive=False)
        for log_box, prog, finished, error in _job_stream('LoRA bake', _target, cancel_token):
            if finished:
                if error:
                    yield (log_box + '\n' + _format_error(error)), 0, None, gr.update(interactive=True)
                else:
                    yield log_box, 100, None, gr.update(interactive=True)
                return
            yield log_box, prog, cancel_token, gr.update(interactive=False)
    except Exception as e:
        yield log_box + '\n' + _format_error(e), 0, None, gr.update(interactive=True)


def do_lora_bake_ui(*args):
    """The registered bake handler: do_lora_bake plus one extra output (the bake-check panel)."""
    holder = {}
    first = True
    n_core = 19                                   # the fixed inputs; anything after them = the extra LoRA slots
    for out in do_lora_bake(*args[:n_core], _holder=holder, extras=tuple(args[n_core:])):
        if first:
            first, extra = False, ('',)
        else:
            extra = (holder.pop('check', gr.skip()),)
        yield (*out, *extra)


# ── LoRA quality tools: analyse · predict · suggest strength · equalise · load recipe · preview ──
LORA_BASE_SLOTS = 4          # always visible
LORA_EXTRA_SLOTS = 8         # revealed one by one with "Add another LoRA" (12 in all)


def _lora_picks(l1, w1, l2, w2, l3, w3, l4, w4, extras=()):
    """-> (slots, picks): slot indexes (0-11) and (name, weight) of every selected LoRA, in order.
    `extras` = the flat (name, weight, name, weight, …) values of the extra slots."""
    slots, picks = [], []
    extra_pairs = list(zip(list(extras)[0::2], list(extras)[1::2]))
    for i, (n, w) in enumerate(((l1, w1), (l2, w2), (l3, w3), (l4, w4), *extra_pairs)):
        if n and n != '(none)':
            slots.append(i)
            picks.append((n, _as_float(w, 1.0)))
    return slots, picks


def _lora_key(base, picks):
    return (base, tuple(n for n, _w in picks))


_STALE = 'The base or LoRA selection changed since the analysis — press “Analyse LoRAs” again.'


def _lora_pred(rep, base, picks, bw_text, unet_w, te_w):
    """-> (html, pred|None). Empty html when there is nothing to show yet."""
    if not rep:
        return '', None
    if rep.get('_key') != _lora_key(base, picks):
        return ui.lora_prediction_html(None, note=_STALE), None
    bw_vec, err = engine.parse_bw(bw_text or '')
    if err:
        return ui.lora_prediction_html(None, note=f'Block weights: {err}'), None
    pred = engine.predict_bake(rep, [w for _n, w in picks], bw_vec, _as_float(unet_w, 1.0), _as_float(te_w, 1.0))
    return ui.lora_prediction_html(pred, engine.advise_strength(pred['rel_total'])), pred


def do_lora_predict(rep, base, l1, w1, l2, w2, l3, w3, l4, w4, unet_w, te_w, bw_text, *extras):
    if not rep:
        return gr.skip()
    _slots, picks = _lora_picks(l1, w1, l2, w2, l3, w3, l4, w4, extras)
    return _lora_pred(rep, base, picks, bw_text, unet_w, te_w)[0]


def do_lora_analyze(base, l1, w1, l2, w2, l3, w3, l4, w4, unet_w, te_w, bw_text, *extras):
    """Yields (report html, report state, prediction html, button)."""
    def _fail(msg):
        return ui.lora_report_html(None, error=msg), None, '', gr.update(interactive=True, value='Analyse LoRAs')
    _slots, picks = _lora_picks(l1, w1, l2, w2, l3, w3, l4, w4, extras)
    if not base:
        yield _fail('Select a base checkpoint first.')
        return
    if not picks:
        yield _fail('Select at least one LoRA.')
        return
    try:
        base_p = guards.safe_child(CHECKPOINTS_DIR, base)
        lora_ps = [guards.safe_child(LORAS_DIR, n) for n, _w in picks]
    except Exception as e:
        yield _fail(_format_error(e))
        return
    token = guards.CancelToken()

    def _target(progress_cb, log_cb):
        return engine.analyze_loras(base_p, lora_ps, progress_cb, log_cb, cancel_token=token)

    yield (ui.progress_html(0, 'Reading the LoRAs…', 'running'), gr.skip(), gr.skip(),
           gr.update(interactive=False, value='Analysing…'))
    try:
        for state in engine.run_with_live_log(_target, 'LoRA analysis', cancel_token=token):
            if state['done']:
                if state['error'] is not None:
                    yield _fail(_format_error(state['error']))
                    return
                rep = state['result']
                rep['_key'] = _lora_key(base, picks)
                findings = engine.stack_findings(rep, [w for _n, w in picks]) if len(picks) > 1 else None
                pred_html, _p = _lora_pred(rep, base, picks, bw_text, unet_w, te_w)
                yield (ui.lora_report_html(rep, findings), rep, pred_html,
                       gr.update(interactive=True, value='Analyse LoRAs'))
                return
            caption = ui.last_meaningful_line('\n'.join(state['logs'])) or 'Reading the LoRAs…'
            yield (ui.progress_html(state['progress'], caption, 'running'), gr.skip(), gr.skip(),
                   gr.update(interactive=False, value='Analysing…'))
    except Exception as e:
        yield _fail(_format_error(e))


def arch_notice_html(*names) -> str:
    """One line under a checkpoint picker: what kind of model the chosen file(s) is. Empty for SD 1.5 / SDXL
    (nothing new to say); for Krea 2 / Z-Image / Anima it explains the 20 slots and the BF16 output."""
    infos = []
    for n in names:
        if not n or n == '(none)':
            continue
        try:
            p = guards.safe_child(CHECKPOINTS_DIR, n)
        except Exception:
            continue
        if p.suffix.lower() != '.safetensors' or not p.is_file():
            continue
        d = dit.detect_file(p)
        if d is not None:
            infos.append((n, d))
    if not infos:
        return ''
    labels = {d.label for _n, d in infos}
    if len(infos) >= 2 and len(labels) > 1:
        return ('<div class="mb-bw mb-bw-error">These files are different kinds of model ('
                + ' / '.join(sorted(labels)) + ') — they cannot be merged together.</div>')
    d = infos[0][1]
    return (f'<div class="mb-help"><b>{d.label}</b> detected. Merged and baked files are saved as <b>BF16</b>, the native '
            f'precision of this model. The 20 block-weight slots are: IN = input side, B01–B18 = the 18 groups of main '
            f'blocks (early → late), OUT = final layer. The named block-weight presets were designed for SDXL, so for '
            f'this model start from <b>All Blocks Equal</b> and change slots by hand.</div>')


def do_make_shortcuts(desktop):
    """Run tools/make_shortcuts.ps1 (Windows only) and say plainly what happened."""
    if os.name != 'nt':
        return _notice_html('Shortcuts with icons are a Windows feature; nothing to do on this system.', ok=False)
    import subprocess
    script = paths.TOOLS_DIR / 'make_shortcuts.ps1'
    if not script.is_file():
        return _notice_html('tools/make_shortcuts.ps1 is missing — update the app and try again.', ok=False)
    cmd = ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script), '-Root', str(paths.APP_ROOT)]
    if desktop:
        cmd.append('-Desktop')
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _notice_html(f'Could not run PowerShell: {html.escape(str(exc))}', ok=False)
    if r.returncode != 0:
        return _notice_html('PowerShell could not create the shortcuts: '
                            + html.escape((r.stderr or r.stdout or 'unknown error').strip()[:300]), ok=False)
    return _notice_html('Done. Look for <b>Model Breeder</b>, <b>Check System</b> and <b>Launch Settings</b> in the app folder'
                        + (' (and the Desktop)' if desktop else '') + ' — they carry the icons.')


def _notice_html(msg, ok=True):
    return f'<div class="mb-help">{msg}</div>' if ok else f'<div class="mb-bw mb-bw-error">{msg}</div>'


def do_lora_suggest(rep, base, l1, w1, l2, w2, l3, w3, l4, w4, unet_w, te_w, bw_text, *extras):
    """-> block-weight text, preset (Custom), weight sliders (4 + extras), prediction html, notice html."""
    skip = [gr.skip()] * (4 + len(extras) // 2)
    slots, picks = _lora_picks(l1, w1, l2, w2, l3, w3, l4, w4, extras)
    if not rep:
        return gr.skip(), gr.skip(), *skip, gr.skip(), _notice_html('Press “Analyse LoRAs” first.', ok=False)
    if rep.get('_key') != _lora_key(base, picks):
        return gr.skip(), gr.skip(), *skip, gr.skip(), _notice_html(_STALE, ok=False)
    unet_w, te_w = _as_float(unet_w, 1.0), _as_float(te_w, 1.0)
    ws = [w for _n, w in picks]
    cur = engine.predict_bake(rep, ws, [1.0] * 20, unet_w, te_w)
    pseudo = {'blocks': [None if r is None else {'rel': r} for r in cur['blocks']]}
    bw = engine.suggest_lora_blocks(pseudo)
    after = engine.predict_bake(rep, ws, bw, unet_w, te_w)
    mult = engine.advise_strength(after['rel_total'])
    new_ws = [max(-2.0, min(2.0, round(w * mult, 2))) for w in ws]
    sliders = list(skip)
    if mult < 1.0:
        for slot, nw in zip(slots, new_ws):
            sliders[slot] = gr.update(value=nw)
    names = engine.names_for(rep)
    tamed = [f'{names[i]} → {v:g}' for i, v in enumerate(bw) if v < 1.0]
    final = engine.predict_bake(rep, new_ws if mult < 1.0 else ws, bw, unet_w, te_w)
    parts = [f'Predicted change: {cur["rel_total"] * 100:.1f}% → <b>{final["rel_total"] * 100:.1f}%</b>.']
    parts.append(('Tamed the spiking blocks: ' + ', '.join(tamed) + '.') if tamed else
                 'No block stands out as a spike — block weights set to 1.')
    if mult < 1.0:
        parts.append(f'Still strong, so every LoRA weight was multiplied by ×{mult:g}.')
    bw_str = ','.join(f'{w:g}' for w in bw)
    pred_html = ui.lora_prediction_html(final, engine.advise_strength(final['rel_total']))
    return bw_str, engine._CUSTOM, *sliders, pred_html, _notice_html(' '.join(parts))


def do_lora_equalise(rep, base, l1, w1, l2, w2, l3, w3, l4, w4, unet_w, te_w, bw_text, *extras):
    """-> weight sliders (4 + extras), prediction html, notice html."""
    skip = [gr.skip()] * (4 + len(extras) // 2)
    slots, picks = _lora_picks(l1, w1, l2, w2, l3, w3, l4, w4, extras)
    if not rep:
        return *skip, gr.skip(), _notice_html('Press “Analyse LoRAs” first.', ok=False)
    if rep.get('_key') != _lora_key(base, picks):
        return *skip, gr.skip(), _notice_html(_STALE, ok=False)
    if len(picks) < 2:
        return *skip, gr.skip(), _notice_html('Equalising balances several LoRAs against each other — add a second one.', ok=False)
    new_ws = [max(-2.0, min(2.0, w)) for w in engine.equalize_weights(rep, [w for _n, w in picks])]
    sliders = list(skip)
    for slot, nw in zip(slots, new_ws):
        sliders[slot] = gr.update(value=nw)
    shown = ', '.join(f'{n}: {w:g} → {nw:g}' for (n, w), nw in zip(picks, new_ws))
    pred_html, _p = _lora_pred(rep, base, [(n, w) for (n, _o), w in zip(picks, new_ws)], bw_text, unet_w, te_w)
    return *sliders, pred_html, _notice_html('Weights adjusted so each LoRA is equally loud (their weights keep their sign): '
                                            + html.escape(shown) + '.')


LORA_RECIPE_OUTPUTS = 16


def _extra_rows_update(n):
    """Visibility of the extra LoRA rows + the Add / Remove buttons for `n` revealed rows."""
    return ((n, gr.update(visible=n < LORA_EXTRA_SLOTS), gr.update(visible=n > 0))
            + tuple(gr.update(visible=i < n) for i in range(LORA_EXTRA_SLOTS)))


def add_lora_row(n):
    n = min(LORA_EXTRA_SLOTS, int(n or 0) + 1)
    return _extra_rows_update(n)


def remove_lora_row(n):
    """Hides the last revealed row and clears it, so a hidden LoRA can never sneak into a bake."""
    n = max(0, int(n or 0))
    if n == 0:
        return _extra_rows_update(0) + tuple(gr.skip() for _ in range(2 * LORA_EXTRA_SLOTS))
    clears = []
    for i in range(LORA_EXTRA_SLOTS):
        clears += [gr.update(value='(none)'), gr.update(value=1.0)] if i == n - 1 else [gr.skip(), gr.skip()]
    return _extra_rows_update(n - 1) + tuple(clears)


def load_lora_recipe_extra(choice):
    """Second half of 'load recipe': LoRAs 5-12 of the file (the first four are handled by load_lora_recipe)."""
    nothing = _extra_rows_update(0) + tuple(gr.skip() for _ in range(2 * LORA_EXTRA_SLOTS))
    try:
        meta = engine.read_metadata(_resolve_meta_choice(choice)) if choice else {}
        rec = engine.lora_recipe_from_metadata(meta) if meta and 'error' not in meta else {}
    except Exception:
        return nothing
    loras = list(rec.get('loras', []))[LORA_BASE_SLOTS:LORA_BASE_SLOTS + LORA_EXTRA_SLOTS]
    have_lo = set(engine.list_loras(LORAS_DIR) or [])
    vals = []
    for i in range(LORA_EXTRA_SLOTS):
        if i < len(loras):
            name, w = loras[i]
            vals += [gr.update(value=name if name in have_lo else '(none)'), gr.update(value=w)]
        else:
            vals += [gr.update(value='(none)'), gr.update(value=1.0)]
    return _extra_rows_update(len(loras)) + tuple(vals)


def load_lora_recipe(choice):
    """-> base, 4 LoRA dropdowns, 4 weights, UNet, TE, block weights, layer rules, final blend, blend text, notice."""
    skip = [gr.skip()] * (LORA_RECIPE_OUTPUTS - 1)
    if not choice:
        return (*skip, _notice_html('Pick a baked file first.', ok=False))
    try:
        meta = engine.read_metadata(_resolve_meta_choice(choice))
    except Exception as e:
        return (*skip, _notice_html(html.escape(_format_error(e)), ok=False))
    if 'error' in meta:
        return (*skip, _notice_html(html.escape(meta['error']), ok=False))
    rec = engine.lora_recipe_from_metadata(meta)
    notes = list(rec.get('notes', []))
    if 'loras' not in rec and 'base' not in rec:
        return (*skip, _notice_html(html.escape(' '.join(notes) or 'No recipe found in this file.'), ok=False))
    have_ck = set(engine.list_checkpoints(CHECKPOINTS_DIR) or [])
    have_lo = set(engine.list_loras(LORAS_DIR) or [])
    base = rec.get('base')
    if base in have_ck:
        base_upd = gr.update(value=base)
    else:
        if base:
            notes.append(f'Base “{base}” is not in input/checkpoints — choose it yourself.')
        base_upd = gr.skip()
    dds, sls = [], []
    loras = rec.get('loras', [])
    for i in range(LORA_BASE_SLOTS):
        if i < len(loras):
            name, w = loras[i]
            if name in have_lo:
                dds.append(gr.update(value=name))
                sls.append(gr.update(value=w))
            else:
                notes.append(f'LoRA “{name}” is not in input/loras — choose it yourself.')
                dds.append(gr.update(value='(none)'))
                sls.append(gr.update(value=w))
        else:
            dds.append(gr.update(value='(none)'))
            sls.append(gr.update(value=1.0))
    msg = f'Loaded the recipe from <b>{html.escape(choice.split("] ", 1)[-1])}</b>. Review it, then press Bake.'
    if notes:
        msg += '<br>' + '<br>'.join('• ' + html.escape(n) for n in notes)
    return (base_upd, *dds, *sls,
            gr.update(value=rec['unet_w']) if 'unet_w' in rec else gr.skip(),
            gr.update(value=rec['te_w']) if 'te_w' in rec else gr.skip(),
            gr.update(value=rec['bw_text']) if 'bw_text' in rec else gr.skip(),
            gr.update(value=rec.get('layer_rules_text', '')),
            gr.update(value=bool(rec.get('final_blend'))),
            gr.update(value=rec['blend_bw_text']) if 'blend_bw_text' in rec else gr.skip(),
            _notice_html(msg))


PREVIEW_DIR = WS.data_dir / 'cache' / 'lora_preview'


def parse_multipliers(text):
    """'0.4, 0.7, 1' -> [0.4, 0.7, 1.0]; (None, error) when invalid. 1-4 values, each 0.05-2, no duplicates."""
    try:
        vals = [float(x) for x in str(text or '').replace(';', ',').split(',') if x.strip()]
    except ValueError:
        return None, 'Use numbers separated by commas, e.g. 0.4, 0.7, 1.0.'
    if not 1 <= len(vals) <= 4:
        return None, 'Give 1 to 4 strengths.'
    if any(not (0.05 <= v <= 2.0) for v in vals):
        return None, 'Each strength must be between 0.05 and 2.'
    out = []
    for v in vals:
        if round(v, 3) not in out:
            out.append(round(v, 3))
    return out, ''


def do_lora_preview(session, base, l1, w1, l2, w2, l3, w3, l4, w4, unet_w, te_w, bw_text, rules_text, mult_text,
                    prompt, neg_prompt, steps, cfg, width, height, seed, clip_skip, scheduler_name,
                    perf_mode=engine.PERF_AUTO, request: gr.Request = None, *extras):
    """Bake the LoRAs at several strengths into temporary files (one at a time, deleted right after use) and
    generate one image of each with the SAME prompt and seed, next to the plain base. Yields (gallery,
    progress html, log, button, session, model pill, generate button)."""
    import shutil
    import tempfile
    session = session or engine.ImageGenSession()
    _remember_session(request, session)
    idle = ui.model_status_html()

    def _out(gallery, prog, log, ok):
        return (gallery, prog, log, gr.update(interactive=ok, value='Preview strengths' if ok else 'Working…'),
                session, idle, gr.update(interactive=False))
    _slots, picks = _lora_picks(l1, w1, l2, w2, l3, w3, l4, w4, extras)
    mults, err = parse_multipliers(mult_text)
    bw_vec, bw_err = engine.parse_bw(bw_text or '')
    rules, rules_err = engine.parse_layer_rules(rules_text)
    problem = (None if base else 'Select a base checkpoint first.') or (None if picks else 'Select at least one LoRA.') \
        or err or (f'Block weights error: {bw_err}' if bw_err else None) or (f'Layer rules error: {rules_err}' if rules_err else None)
    if problem:
        yield _out(gr.skip(), ui.progress_html(0, problem, 'notice'), '', True)
        return
    try:
        base_p = guards.safe_child(CHECKPOINTS_DIR, base)
        lora_ps = [str(guards.safe_child(LORAS_DIR, n)) for n, _w in picks]
    except Exception as e:
        yield _out(gr.skip(), ui.progress_html(0, _format_error(e), 'error'), '', True)
        return
    unet_w, te_w = _as_float(unet_w, 1.0), _as_float(te_w, 1.0)
    token = guards.CancelToken()
    stages = [('Base (no LoRA)', None)] + [(f'LoRA ×{m:g}', m) for m in mults]

    def _target(progress_cb, log_cb):
        import random
        try:
            sd = int(seed) if seed is not None and int(seed) >= 0 else random.randint(0, 2 ** 31 - 1)
        except (TypeError, ValueError):
            sd = random.randint(0, 2 ** 31 - 1)
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix='run_', dir=str(PREVIEW_DIR)))
        results, n = [], len(stages)
        try:
            for i, (label, m) in enumerate(stages):
                token.check()
                lo, span = i / n * 100.0, 100.0 / n
                path = base_p
                if m is not None:
                    path = tmp / f'preview_{i}.safetensors'
                    log_cb(f'[{i + 1}/{n}] Baking {label}…')
                    engine.bake_lora_stage(base_p, [(p, w * m) for p, (_n, w) in zip(lora_ps, picks)], bw_vec, path,
                                           True, lambda p, lo=lo, span=span: progress_cb(lo + span * 0.3 * p / 100.0),
                                           log_cb, unet_w=unet_w, te_w=te_w, cancel_token=token, layer_rules=rules)
                try:
                    r = engine.compare_checkpoints(
                        session, [(label, path)], prompt, neg_prompt, steps, cfg, width, height, sd, clip_skip,
                        scheduler_name, lambda p, lo=lo, span=span: progress_cb(lo + span * (0.3 + 0.7 * p / 100.0)),
                        log_cb, cancel_token=token, perf_mode=perf_mode)
                    results.extend(r)
                finally:
                    if m is not None:
                        guards.unlink_quiet(path)        # one temporary checkpoint on disk at a time
            progress_cb(100)
            return results
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    log_box = ''
    yield _out([], ui.progress_html(0, 'Starting…', 'running'), '', False)
    try:
        for state in engine.run_with_live_log(_target, 'LoRA strength preview', cancel_token=token):
            log_box = '\n'.join(state['logs'])
            if state['done']:
                if state['error'] is not None:
                    yield _out(gr.skip(), ui.progress_html(0, ui.last_meaningful_line(_format_error(state['error'])), 'error'),
                               log_box + '\n' + _format_error(state['error']), True)
                    return
                res = state['result'] or []
                gallery = [(r['image'], f"{r['label']} · seed {r['seed']}") for r in res if r['image'] is not None]
                failed = [r for r in res if r['image'] is None]
                caption = (f'Previewed {len(gallery)} image(s) with one seed'
                           + (f' — {len(failed)} failed, see the log' if failed else ''))
                yield _out(gallery, ui.progress_html(100, caption, 'done' if gallery else 'error'), log_box, True)
                return
            yield _out(gr.skip(), ui.progress_html(state['progress'], ui.last_meaningful_line(log_box) or 'Working…', 'running'),
                       log_box, False)
    except Exception as e:
        yield _out(gr.skip(), ui.progress_html(0, ui.last_meaningful_line(_format_error(e)), 'error'),
                   log_box + '\n' + _format_error(e), True)



# ─────────────────────────────────────────────────────────────────────────
# Tab: VAE Baker
# ─────────────────────────────────────────────────────────────────────────
@_progress_adapter(prog_idx=1, log_idx=0, btn_idx=3, run_label='Baking…', idle_label='Bake VAE')
def do_vae_bake(ckpt_choice, vae_choice, replace_existing, out_name, fp16):
    """Yields (log, progress, cancel_token_state, button_update)."""
    log_box = ''
    try:
        if not ckpt_choice or not vae_choice:
            yield 'Select both a checkpoint and a VAE.', 0, None, gr.update()
            return
        cp, vp = guards.safe_child(CHECKPOINTS_DIR, ckpt_choice), guards.safe_child(VAE_DIR, vae_choice)
        out_p = _auto_out(OUTPUT_CKPT_DIR, out_name, f'{cp.stem[:40]}_vae')
        cancel_token = guards.CancelToken()

        def _target(progress_cb, log_cb):
            engine.bake_vae(cp, vp, out_p, bool(fp16), bool(replace_existing), progress_cb, log_cb,
                            cancel_token=cancel_token)

        yield log_box, 0, cancel_token, gr.update(interactive=False)
        for log_box, prog, finished, error in _job_stream('VAE bake', _target, cancel_token):
            if finished:
                if error:
                    yield (log_box + '\n' + _format_error(error)), 0, None, gr.update(interactive=True)
                else:
                    yield log_box, 100, None, gr.update(interactive=True)
                return
            yield log_box, prog, cancel_token, gr.update(interactive=False)
    except Exception as e:
        yield log_box + '\n' + _format_error(e), 0, None, gr.update(interactive=True)


# ─────────────────────────────────────────────────────────────────────────
# Tab: Quantize / storage conversion
# ─────────────────────────────────────────────────────────────────────────
QUANT_FP16 = 'Compatible FP16 safetensors checkpoint'
QUANT_INT8 = 'Reversible INT8 archive (Model Breeder only)'
QUANT_RESTORE = 'Restore a Model Breeder quantized archive to FP16'
# Action label -> engine.QUANT_MODES id for the multi-format quantizer.
QUANT_MODE_ACTIONS = {f'{v[0]}': k for k, v in engine.QUANT_MODES.items()}
QUANT_ACTIONS = ([QUANT_FP16] + [lbl for lbl, m in QUANT_MODE_ACTIONS.items() if m in ('bf16', 'fp8_e4m3', 'fp8_e5m2', 'fp8_scaled', 'nvfp4')]
                 + [QUANT_INT8] + [lbl for lbl, m in QUANT_MODE_ACTIONS.items() if m == 'int4'] + [QUANT_RESTORE])


def quant_help_html(action) -> str:
    """One-paragraph explanation of the chosen conversion: what it does and what can load the result."""
    if action == QUANT_FP16:
        text = 'Every floating tensor becomes FP16. A normal checkpoint that any Stable Diffusion loader opens.'
    elif action == QUANT_INT8:
        text = ('Per-tensor symmetric INT8 with a scale per tensor (~50% of FP16). Saved in <code>output/quantized</code>; '
                'restore it here before use.')
    elif action == QUANT_RESTORE:
        text = 'Turns any Model Breeder quantized archive (INT8, FP8 scaled, NVFP4, INT4) back into a normal FP16 checkpoint.'
    elif action in QUANT_MODE_ACTIONS:
        mode = QUANT_MODE_ACTIONS[action]
        _lbl, kind, desc = engine.QUANT_MODES[mode]
        where = ('Saved in <code>output/checkpoints</code>.' if kind == 'plain'
                 else 'Saved in <code>output/quantized</code>; restore it here to get a normal FP16 file back.')
        text = f'{_md_escape_html(desc)} {where}'
        if mode != 'bf16':
            text += (' Only large 2-D+ weight tensors are quantized; norms, biases, embeddings and (optionally) '
                     'the first/last layers and VAE stay 16-bit.')
    else:
        text = ''
    return f'<div class="mb-muted">{text}</div>'


def _md_escape_html(s) -> str:
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('`', '')


@_progress_adapter(prog_idx=1, log_idx=0, btn_idx=3, run_label='Working…', idle_label='Run conversion')
def do_quantize(action, checkpoint_choice, archive_name, out_name, keep_sensitive=True):
    """Run explicit, format-aware conversions.

    FP8 / NVFP4 / INT4 are written with the actual numerics of those formats. "Plain" outputs
    (BF16, FP8 direct cast) stay ordinary checkpoints; "archive" outputs (scaled FP8, NVFP4, INT4,
    INT8) carry extra scale tensors and are kept in output/quantized with a one-click restore.
    GGUF is intentionally not offered: it needs model-family graph metadata a bare SD checkpoint lacks.
    """
    log_box = ''
    try:
        if action == QUANT_RESTORE:
            if not archive_name:
                yield 'Choose a quantized archive first.', 0, None, gr.update()
                return
            source = guards.safe_child(QUANTIZED_DIR, archive_name)
            stem = f'{source.stem}_restored_fp16'
            dest_dir = OUTPUT_CKPT_DIR
            convert = engine.restore_quantized
        else:
            if not checkpoint_choice:
                yield 'Choose a checkpoint first.', 0, None, gr.update()
                return
            source = _resolve_prefixed_choice(checkpoint_choice, CHECKPOINTS_DIR)
            if action == QUANT_FP16:
                stem, dest_dir, convert = f'{source.stem}_fp16', OUTPUT_CKPT_DIR, engine.convert_checkpoint_fp16
            elif action == QUANT_INT8:
                stem, dest_dir, convert = f'{source.stem}_int8', QUANTIZED_DIR, engine.quantize_checkpoint_int8
            elif action in QUANT_MODE_ACTIONS:
                mode = QUANT_MODE_ACTIONS[action]
                kind = engine.QUANT_MODES[mode][1]
                stem = f'{source.stem}_{mode}'
                dest_dir = OUTPUT_CKPT_DIR if kind == 'plain' else QUANTIZED_DIR

                def convert(src, dst, progress_cb, log_cb, cancel_token=None, _m=mode, _k=bool(keep_sensitive)):
                    engine.quantize_checkpoint(src, dst, _m, progress_cb, log_cb, cancel_token, keep_sensitive=_k)
            else:
                raise ValueError(f'Unknown conversion action: {action}')
        if not source.exists():
            raise ValueError(f'File not found: {source.name}')
        wanted = guards.safe_filename((out_name or '').strip() or f'{stem}.safetensors')
        if not wanted.lower().endswith('.safetensors'):
            wanted += '.safetensors'
        out_path = guards.unique_path(dest_dir, wanted)
        token = guards.CancelToken()

        def _target(progress_cb, log_cb):
            convert(source, out_path, progress_cb, log_cb, cancel_token=token)

        yield log_box, 0, token, gr.update(interactive=False)
        for log_box, prog, finished, error in _job_stream('Quantize / convert', _target, token):
            if finished:
                if error:
                    yield log_box + '\n' + _format_error(error), 0, None, gr.update(interactive=True)
                else:
                    yield log_box, 100, None, gr.update(interactive=True)
                return
            yield log_box, prog, token, gr.update(interactive=False)
    except Exception as e:
        yield log_box + '\n' + _format_error(e), 0, None, gr.update(interactive=True)


# ─────────────────────────────────────────────────────────────────────────
# Tab: Metadata Reader
# ─────────────────────────────────────────────────────────────────────────
def do_read_metadata(choice):
    if not choice:
        return 'Select a checkpoint first.'
    try:
        path = _resolve_meta_choice(choice)
        if not path.exists():
            return f'File not found: {path.name}'
        meta = engine.read_metadata(path)
        header = f'**File:** `{_md_escape(path.name)}`  ({_fmt_size(path.stat().st_size)})\n\n'
        return header + engine.format_metadata_markdown(meta)
    except Exception as e:
        return _format_error(e)


# ─────────────────────────────────────────────────────────────────────────
# Tab: Image Generator
# ─────────────────────────────────────────────────────────────────────────
# Each browser session gets its own ImageGenSession via gr.State, but
# ImageGenSession itself guarantees only ONE pipeline is resident process-wide
# (a newer load evicts any other session's model), so reloading the page can
# never stack multi-GB pipelines in VRAM.

ARCH_CHOICES = [(preset['label'], key) for key, preset in engine.ARCH_PRESETS.items()]


def _arch_is_legacy(arch_key: str) -> bool:
    return engine.ARCH_PRESETS.get(arch_key, {}).get('kind') == 'legacy_single_file'


def transformer_file_choices(arch_key) -> list:
    """'Model file' choices for Z-Image / Krea 2 / Anima: every checkpoint of that type among your input and output
    files (only headers are read)."""
    want = engine.TRANSFORMER_FILE_ARCHS.get(arch_key)
    found = []
    if want:
        for name in refresh_all_dropdowns()[3]:
            try:
                p = _resolve_gen_ckpt_choice(name)
                if p.suffix.lower() == '.safetensors':
                    info = dit.detect_file(p)
                    if info is not None and info.arch == want:
                        found.append(name)
            except Exception:
                continue
    return found


_PART_PREFIXES = (('[input] ', CHECKPOINTS_DIR), ('[output] ', OUTPUT_CKPT_DIR), ('[other] ', OTHER_DIR))


def part_file_choices(arch_key, role: str) -> list:
    """'Text encoder' / 'VAE' choices: local files (and, for text encoders, folders of shards) whose tensors are the
    kind this architecture needs."""
    arch = engine.TRANSFORMER_FILE_ARCHS.get(arch_key)
    if not arch:
        return []
    want = local_parts.NEEDS[arch][role]
    home = TEXT_ENCODERS_DIR if role == 'te' else VAE_DIR
    places = [('', home), ('[other] ', OTHER_DIR)] + ([('[input] ', CHECKPOINTS_DIR)] if role == 'te' else [])
    found = []
    for prefix, folder in places:
        try:
            entries = sorted(folder.iterdir(), key=lambda f: f.name.lower())
        except OSError:
            continue
        for f in entries:
            usable = f.suffix.lower() == '.safetensors' if f.is_file() else (role == 'te' and f.is_dir())
            if usable and not f.name.startswith('.') and local_parts.kind_of(f, role) == want:
                found.append(prefix + f.name)
    return found


def _resolve_part(value, default_dir: Path):
    """A dropdown entry, or a full path the user pasted (Windows' "Copy as path" adds quotes) -> a path, or None."""
    v = str(value or '').strip().strip('"').strip("'").strip()
    if not v or v == 'None':                                # 'None' = nothing downloaded for this slot
        return None
    if Path(v).is_absolute():
        return Path(v)
    for prefix, base in _PART_PREFIXES:
        if v.startswith(prefix):
            return guards.safe_child(base, v[len(prefix):])
    return guards.safe_child(default_dir, v)


NO_PART = 'None'          # shown in the model / text-encoder / VAE pickers when nothing suitable is downloaded


def on_transformer_choices(arch_key, model_file=None, te_file=None, vae_file=None):
    """Re-list the three local files (after a refresh or an architecture change). A selection that still fits is kept;
    otherwise the first matching file is picked."""
    want = arch_key in engine.TRANSFORMER_FILE_ARCHS
    out = []
    for current, choices, home in (
            (model_file, transformer_file_choices(arch_key), OUTPUT_CKPT_DIR),
            (te_file, part_file_choices(arch_key, 'te'), TEXT_ENCODERS_DIR),
            (vae_file, part_file_choices(arch_key, 'vae'), VAE_DIR)):
        keep = current in choices
        if not keep and current and current != NO_PART:    # a pasted full path stays as typed
            typed = str(current).strip().strip('"')
            keep = Path(typed).is_absolute() and Path(typed).exists()
        value = current if keep else (choices[0] if choices else NO_PART)
        listed = choices if not keep or current in choices else [current] + choices
        out.append(gr.update(visible=want, choices=listed or [NO_PART], value=value))
    return tuple(out)


def on_arch_change(arch_key):
    """Toggle fields per architecture: the checkpoint dropdown for legacy SD1.5/SDXL files (the three local file
    pickers of the other models are handled by on_transformer_choices); also sets sensible size/steps/CFG defaults and
    hides the scheduler and clip-skip controls where they have no effect."""
    preset = engine.ARCH_PRESETS.get(arch_key, {})
    legacy = preset.get('kind') == 'legacy_single_file'
    notes = preset.get('notes', '')
    if arch_key == 'sd15':
        res = RES_1_SD15
    elif arch_key == 'auto':
        res = gr.update()
    else:
        res = RES_1_XL
    return (
        gr.update(visible=legacy),                                                # gen_ckpt_dd
        gr.update(value=notes, visible=bool(notes)),                              # arch_notes
        gr.update(value=preset.get('default_steps', 28)),                         # steps
        gr.update(value=preset.get('default_guidance_scale', 7.0)),               # cfg
        res,                                                                      # size preset
        gr.update(visible=legacy),                                                # scheduler
        gr.update(visible=legacy),                                                # clip skip
    )


RES_1_SD15 = '512x512 (SD1.5 square)'
RES_1_XL = '1024x1024 (SDXL / DiT square)'


@_load_adapter
def do_load_checkpoint(session, ckpt_name, arch_key, model_file, te_file, vae_file, scheduler_name,
                       perf_mode=engine.PERF_AUTO, request: gr.Request = None):
    """Streaming generator: loading a multi-GB model takes a while; Stop takes effect between tensors / stages."""
    session = session or engine.ImageGenSession()
    _remember_session(request, session)
    log_box = ''
    legacy = _arch_is_legacy(arch_key)
    if legacy and not ckpt_name:
        yield session, 'Select a checkpoint first.', None, gr.update(interactive=False)
        return
    try:
        checkpoint_path, transformer_file, te_path, vae_path = '', None, None, None
        if legacy:
            checkpoint_path = str(_resolve_gen_ckpt_choice(ckpt_name))
        else:
            paths = [_resolve_part(model_file, OUTPUT_CKPT_DIR), _resolve_part(te_file, TEXT_ENCODERS_DIR),
                     _resolve_part(vae_file, VAE_DIR)]
            transformer_file, te_path, vae_path = [str(p) if p else None for p in paths]
    except Exception as e:
        yield session, _format_error(e), None, gr.update(interactive=False)
        return

    cancel_token = guards.CancelToken()

    def _target(progress_cb, log_cb):
        return session.load(
            checkpoint_path, scheduler_name, log_cb, progress_cb,
            arch_key=arch_key, text_encoder_override=te_path, vae_override=vae_path,
            cancel_token=cancel_token, perf_mode=perf_mode, transformer_file=transformer_file)

    try:
        yield session, log_box, cancel_token, gr.update(interactive=False)
        for log_box, _prog, finished, error in _job_stream('Load checkpoint', _target, cancel_token):
            if finished:
                if error:
                    # A failure after unload() leaves no model; before it, the old one survives.
                    yield (session, log_box + '\n' + _format_error(error), None,
                           gr.update(interactive=session.pipe is not None))
                else:
                    yield session, log_box, None, gr.update(interactive=True)
                return
            yield session, log_box, cancel_token, gr.update(interactive=False)
    except Exception as e:
        yield session, log_box + '\n' + _format_error(e), None, gr.update(interactive=session.pipe is not None)


@_gen_adapter
def do_generate(session, prompt, neg_prompt, steps, cfg, width, height, seed, n_images, clip_skip,
                scheduler_name):
    """Streaming generator: yields (gallery, log, cancel_token, pct, button_update). The gallery grows as
    each image finishes (captioned with its seed); while an image is still denoising its approximate
    live preview goes to the blurred stage above the gallery. Each PNG is saved the moment it finishes, and heavy outputs
    are only re-sent when they actually changed."""
    if session is None or session.pipe is None:
        yield [], 'Load a checkpoint first.', None, 0, gr.update(interactive=True)
        return

    gallery_items, log_box = [], ''
    cancel_token = guards.CancelToken()
    stamp = time.strftime('%Y%m%d-%H%M%S')
    try:      # what is really generated (out-of-range values are clamped) is what the metadata should say
        c_w, c_h, c_steps, c_cfg, c_n, c_clip = guards.clamp_generation_request(
            width, height, steps, cfg, n_images, clip_skip)
    except Exception:
        c_w, c_h, c_steps, c_cfg, c_n, c_clip = width, height, steps, cfg, n_images, clip_skip

    def _target(progress_cb, log_cb, preview_cb, image_cb):
        gen = session.generate_stream(
            prompt, neg_prompt, steps, cfg, width, height, seed, n_images, clip_skip,
            scheduler_name, progress_cb, log_cb, cancel_token=cancel_token, preview_cb=preview_cb)
        for _kind, img, idx, this_seed in gen:
            # timestamped: the same seed twice must not overwrite the earlier picture
            out_p = guards.unique_path(OUTPUT_IMAGES_DIR, f'gen_{stamp}_s{this_seed}_{idx}.png')
            try:
                try:
                    meta = imagemeta.build(
                        prompt, neg_prompt, steps=c_steps, cfg=c_cfg, seed=this_seed, width=img.size[0],
                        height=img.size[1], sampler=scheduler_name, model=session.loaded_name or '',
                        clip_skip=c_clip, arch=session.arch or '', perf=session.perf_mode or '',
                        version=dialogs.APP_VERSION, image_index=idx, batch=c_n)
                    info = imagemeta.pnginfo(meta)
                except Exception as e:         # metadata is a bonus; the picture itself must always be saved
                    logger.warning('could not build image metadata: %s', e)
                    info = None
                img.save(str(out_p), pnginfo=info) if info is not None else img.save(str(out_p))
                log_cb(f'  saved -> {out_p.name}')
            except Exception as e:
                log_cb(f'  ⚠ could not save image {idx}: {e}')
            image_cb(img, idx, this_seed)

    try:
        stage_w, stage_h = c_w, c_h
        preview_b64 = ''
        yield _gallery_update(gallery_items, True), '', cancel_token, (0, '', stage_w, stage_h), gr.update(interactive=False)
        last_version, state = -1, None
        for state in engine.run_generation_stream(_target, job_name='Image generation',
                                                  cancel_token=cancel_token):
            log_box = '\n'.join(state['logs'])
            progress_pct = int(state['progress'] * 100)
            if state['version'] != last_version:
                last_version = state['version']
                gallery_items = [(img, f'seed {s_}') for img, _i, s_ in state['images']]
                preview_b64 = _preview_b64(state['preview'][0]) if state['preview'] and not state['done'] else ''
                # The last picture of the run is NOT put under the loading stage (that made the card grow and jump for a
                # moment): it goes out in the final update, in the same message that removes the stage.
                g_upd = _gallery_update(gallery_items, True) if len(gallery_items) < int(c_n) else gr.update()
            else:
                g_upd = gr.update()
            if state['done']:
                break
            yield g_upd, log_box, cancel_token, (progress_pct, preview_b64, stage_w, stage_h), gr.update(interactive=False)
        err = state.get('error') if state else None
        final_gallery = [(img, f'seed {s_}') for img, _i, s_ in (state['images'] if state else [])]
        if err is not None:
            if isinstance(err, guards.OperationCancelled):
                log_box += f'\n⏹ Cancelled — kept {len(final_gallery)} image(s) already generated.'
            else:
                log_box += '\n' + _format_error(err)
            yield _gallery_update(final_gallery), log_box, None, 0, gr.update(interactive=True)
        else:
            yield _gallery_update(final_gallery), log_box, None, 100, gr.update(interactive=True)
    except Exception as e:
        yield _gallery_update(gallery_items), log_box + '\n' + _format_error(e), None, 0, gr.update(interactive=True)


def _gallery_update(items, running=False):
    """Gallery value + a column count that keeps up to 8 tiles inside the preview box without scrolling.
    While a job runs and nothing has finished yet the (empty) gallery is hidden, so no blank placeholder sits
    under the live stage."""
    return gr.update(value=items, columns=2 if len(items) <= 4 else 3, visible=bool(items) or not running)


# ── Gallery sub-tab (v2.3) ────────────────────────────────────────────────
GALLERY_LIMIT = 200
_GAL_EMPTY = ('<div class="mb-meta-empty">Click a picture to see it full size together with the prompt and '
              'settings it was made with.</div>')


def _thumb_dir() -> Path:
    return _CACHE_DIR / 'mb-thumbs'


def gallery_refresh():
    """-> (gallery tiles, paths state, count line). Tiles are small cached thumbnails, so listing 200 pictures
    does not copy 200 full-size PNGs into Gradio's cache."""
    files = imagemeta.list_images(OUTPUT_IMAGES_DIR, GALLERY_LIMIT)
    tiles, paths = [], []
    for f in files:
        t = imagemeta.thumbnail(f, _thumb_dir())
        if t is None:
            continue
        try:
            cap = time.strftime('%b %d  %H:%M', time.localtime(f.stat().st_mtime))
        except OSError:
            cap = f.stem
        tiles.append((str(t), cap))
        paths.append(str(f))
    imagemeta.prune_thumbs(_thumb_dir())
    if not tiles:
        note = '<div class="mb-meta-empty">No pictures yet — images you generate appear here.</div>'
    else:
        note = (f'<div class="mb-muted">{len(tiles)} picture(s), newest first'
                f'{" (showing the latest " + str(GALLERY_LIMIT) + ")" if len(tiles) >= GALLERY_LIMIT else ""}.'
                f' Folder: {html.escape(str(OUTPUT_IMAGES_DIR))}</div>')
    return gr.update(value=tiles), paths, note


def gallery_select(paths, evt: gr.SelectData):
    """A tile was clicked -> (full picture, metadata panel, selected path)."""
    try:
        idx = int(evt.index if not isinstance(evt.index, (list, tuple)) else evt.index[0])
        path = Path((paths or [])[idx]).resolve()
    except (TypeError, ValueError, IndexError):
        return gr.skip(), _GAL_EMPTY, None
    # only ever open files from the output folder (the list came from there, but be strict anyway)
    try:
        path.relative_to(Path(OUTPUT_IMAGES_DIR).resolve())
    except ValueError:
        return gr.skip(), _GAL_EMPTY, None
    if not path.is_file():
        return gr.skip(), '<div class="mb-meta-none">That file no longer exists. Press Refresh.</div>', None
    try:
        from PIL import Image
        with Image.open(str(path)) as im:
            full = im.convert('RGB') if im.mode not in ('RGB', 'RGBA') else im.copy()
    except Exception as e:
        return gr.skip(), f'<div class="mb-meta-none">Could not open this picture: {html.escape(str(e))}</div>', None
    return full, imagemeta.info_html(imagemeta.read(path), path.name), str(path)


def gallery_use_settings(path):
    """'Use these settings': copy the picture's recipe into the Generator and switch to it."""
    meta = imagemeta.read(path) if path else None
    vals = imagemeta.settings_from(meta) if meta else None
    if not vals:
        _toast('warn', 'This picture has no settings stored in it.')
        return (*([gr.skip()] * 8), gr.skip())
    _toast('info', 'Settings copied to the Generator.')
    g = vals.get
    return (gr.update(value=g('prompt')) if 'prompt' in vals else gr.skip(),
            gr.update(value=g('negative')) if 'negative' in vals else gr.skip(),
            gr.update(value=g('steps')) if 'steps' in vals else gr.skip(),
            gr.update(value=g('cfg')) if 'cfg' in vals else gr.skip(),
            gr.update(value=g('width')) if 'width' in vals else gr.skip(),
            gr.update(value=g('height')) if 'height' in vals else gr.skip(),
            gr.update(value=g('seed')) if 'seed' in vals else gr.skip(),
            gr.update(value=g('clip_skip')) if 'clip_skip' in vals else gr.skip(),
            gr.Tabs(selected='gen_sub_gen'))


def do_compare(session, name_a, name_b, name_m, prompt, neg_prompt, steps, cfg, width, height, seed,
               clip_skip, scheduler_name, perf_mode=engine.PERF_AUTO, request: gr.Request = None):
    """Same prompt + seed through A, B and the merge. Yields (gallery, progress html, log, compare button,
    session, model-status pill, generate button). The current model is unloaded first (one model at a time)."""
    session = session or engine.ImageGenSession()
    _remember_session(request, session)
    picks = [('A', name_a), ('B', name_b), ('Merge', name_m)]
    chosen = [(lbl, n) for lbl, n in picks if n]
    idle = ui.model_status_html()

    def _out(gallery, prog, log, btn_ok, gen_btn=None):
        return (gallery, prog, log, gr.update(interactive=btn_ok, value='Compare' if btn_ok else 'Comparing…'),
                session, idle, gr.update(interactive=False) if gen_btn is None else gen_btn)
    if len(chosen) < 2:
        yield _out(gr.skip(), ui.progress_html(0, 'Pick at least two checkpoints to compare.', 'notice'), '', True, gr.skip())
        return
    try:
        items = [(f'{lbl}: {Path(n.split("] ", 1)[-1]).name}', _resolve_gen_ckpt_choice(n)) for lbl, n in chosen]
    except Exception as e:
        yield _out(gr.skip(), ui.progress_html(0, _format_error(e), 'error'), '', True, gr.skip())
        return
    cancel_token = guards.CancelToken()

    def _target(progress_cb, log_cb):
        return engine.compare_checkpoints(session, items, prompt, neg_prompt, steps, cfg, width, height, seed,
                                          clip_skip, scheduler_name, progress_cb, log_cb,
                                          cancel_token=cancel_token, perf_mode=perf_mode)
    log_box = ''
    yield _out([], ui.progress_html(0, 'Starting…', 'running'), '', False)
    try:
        for state in engine.run_with_live_log(_target, 'Compare checkpoints', cancel_token=cancel_token):
            log_box = '\n'.join(state['logs'])
            if state['done']:
                err = state['error']
                if err is not None:
                    yield _out(gr.skip(), ui.progress_html(0, ui.last_meaningful_line(_format_error(err)), 'error'),
                               log_box + '\n' + _format_error(err), True)
                    return
                results = state['result'] or []
                gallery = [(r['image'], f"{r['label']} · seed {r['seed']}") for r in results if r['image'] is not None]
                failed = [r for r in results if r['image'] is None]
                caption = (f'Compared {len(gallery)} model(s) with one seed'
                           + (f' — {len(failed)} failed, see the log' if failed else ''))
                yield _out(gallery, ui.progress_html(100, caption, 'done' if gallery else 'error'), log_box, True)
                return
            yield _out(gr.skip(), ui.progress_html(state['progress'], ui.last_meaningful_line(log_box) or 'Working…', 'running'),
                       log_box, False)
    except Exception as e:
        yield _out(gr.skip(), ui.progress_html(0, ui.last_meaningful_line(_format_error(e)), 'error'),
                   log_box + '\n' + _format_error(e), True)


def prefill_compare(a_name, b_name, merged_name):
    """After a merge: set the comparison dropdowns to A, B and the new file (no-op if the merge did not finish)."""
    if not merged_name:
        return gr.skip(), gr.skip(), gr.skip()
    _toast('info', 'Merge saved — ready to compare it with A and B in the Generate tab.')
    return (gr.update(value=f'[input] {a_name}' if a_name else None),
            gr.update(value=f'[input] {b_name}' if b_name else None),
            gr.update(value=f'[output] {merged_name}'))


RES_PRESETS = {
    '512x512 (SD1.5 square)': (512, 512), '512x768 (SD1.5 portrait)': (512, 768),
    '768x512 (SD1.5 landscape)': (768, 512), '768x768 (SD1.5 square)': (768, 768),
    '1024x1024 (SDXL / DiT square)': (1024, 1024), '832x1216 (SDXL / DiT portrait)': (832, 1216),
    '1216x832 (SDXL / DiT landscape)': (1216, 832), '1344x768 (SDXL / DiT wide)': (1344, 768),
    '768x1344 (SDXL / DiT tall)': (768, 1344),
}

# The size tiles (v3.5): the ratio and the exact pixels under a little frame of that shape (drawn in theme.py).
_RES_RATIOS = {(512, 512): '1:1', (512, 768): '2:3', (768, 512): '3:2', (768, 768): '1:1', (1024, 1024): '1:1',
               (832, 1216): '2:3', (1216, 832): '3:2', (1344, 768): '16:9', (768, 1344): '9:16'}
RES_TILES = [(f'{_RES_RATIOS[wh]}\n{wh[0]}×{wh[1]}', key) for key, wh in RES_PRESETS.items()]



# ─────────────────────────────────────────────────────────────────────────
# Build the UI
#   Header  : brand · live status chips · Stop
#   Tabs    : Merge (Checkpoints | LoRA | VAE) · Generate · Library
# Layout rule: settings on the left, a sticky "run" panel (button, live progress,
# log) on the right — so the thing you press is always in view.
# ─────────────────────────────────────────────────────────────────────────
def _card(*classes):
    return gr.Column(elem_classes=['mb-card', *classes])


def _title(title: str, subtitle: str = ''):
    return gr.HTML(ui.card_title_html(title, subtitle))


def _run_panel(button_label: str, name_placeholder: str, extra=None, log_rows: int = 12, after=None):
    """The right-hand 'Output & run' column shared by every merge flavour."""
    with gr.Column(scale=4, min_width=320, elem_classes=['mb-sticky']):
        with _card():
            _title('Output')
            if extra:
                extra()
            name_tb = gr.Textbox(label='File name', placeholder=name_placeholder,
                                 info='Leave blank for an automatic name. Saved to output/checkpoints/.')
            fp16_cb = gr.Checkbox(label='Save as FP16 (half the size — recommended)', value=True,
                                 info='Krea 2, Z-Image and Anima files are always saved as BF16 instead (their native precision).')
            run_btn = gr.Button(button_label, variant='primary', elem_classes=['mb-run'])
            progress = gr.HTML('')
            stop_btn = gr.Button('Stop', size='sm', elem_classes=['mb-ghost', 'mb-stop'])
        with gr.Accordion('Activity log', open=False, elem_classes=['mb-acc']):
            log = gr.Textbox(show_label=False, lines=log_rows, max_lines=log_rows + 12, interactive=False,
                             elem_classes=['mb-log'], autoscroll=False)
        if after:
            after()
        token = gr.State(None)
    return name_tb, fp16_cb, run_btn, progress, stop_btn, log, token


def preset_note_html(descs: dict, name) -> str:
    text = (descs or {}).get(name or '')
    return f'<div class="mb-preset-note">{html.escape(text)}</div>' if text else ''


def _bw_editor(recipes: dict, default_recipe: str, label: str, descs=None):
    """Preset + text vector + live bar chart (+ a one-line note about the chosen preset)."""
    preset = gr.Dropdown(label='Preset', choices=list(recipes), value=default_recipe)
    if descs:
        note = gr.HTML(preset_note_html(descs, default_recipe), padding=False)
        preset.change(lambda n: preset_note_html(descs, n), inputs=preset, outputs=note,
                      show_progress='hidden', queue=False)
    text = gr.Textbox(label=label, value=recipes[default_recipe], lines=1,
                      info='20 values: BASE, IN00–IN08, MID, OUT00–OUT08')
    chart = gr.HTML(render_bw(recipes[default_recipe]))
    text.change(render_bw, inputs=text, outputs=chart, show_progress='hidden')
    return preset, text, chart


def build_app() -> gr.Blocks:
    # Choices are filled at build time (and refreshed on tab change / with the ↻ buttons), so every
    # dropdown is valid immediately and never depends on the page-load event having fired.
    _ck, _lo, _va, _gen, _meta, _quant = refresh_all_dropdowns()
    _lo_opts = ['(none)'] + _lo
    default_method = engine.METHOD_OPTS[0][0]

    with gr.Blocks(title='Model Breeder', theme=THEME, css=CSS + icons.css(), fill_width=True,
                   delete_cache=(1800, 7200)) as demo:   # every 30 min, drop cached files older than 2 h

        # ── Header ─────────────────────────────────────────────────────
        with gr.Row(elem_classes=['mb-header']):
            gr.HTML(ui.brand_html(str(DATA_DIR)), padding=False)
            status_html = gr.HTML(ui.status_chips_html(), padding=False)
            res_mode_hdr = gr.Radio(resources.LABELS, value=resources.label_for(resources.current()), show_label=False,
                                    container=False, scale=0, min_width=260, elem_classes=['mb-seg', 'mb-resmode'],
                                    elem_id='mb-resmode')
            header_stop_btn = gr.Button('Stop', size='sm', scale=0, min_width=84, elem_classes=['mb-stop'],
                                        elem_id='mb-header-stop')
            quit_btn = gr.Button('Quit app', size='sm', scale=0, min_width=96, elem_classes=['mb-quit'],
                                 elem_id='mb-quit')
            about_btn = gr.Button('?', size='sm', scale=0, min_width=34, elem_classes=['mb-about-btn'],
                                  elem_id='mb-about-btn')
            lock_btn = gr.Button('Lock', size='sm', scale=0, min_width=84, elem_classes=['mb-ghost', 'mb-lock-btn'],
                                 elem_id='mb-lock-btn')
            quit_confirm = gr.Textbox(visible=False, value='')
        status_last = gr.State('')
        status_timer = gr.Timer(1)      # 1 s: live RAM / CPU / VRAM / GPU load
        status_timer.tick(status_tick, inputs=status_last, outputs=[status_html, status_last],
                          show_progress='hidden', queue=False, concurrency_limit=None)   # never waits behind a long job
        header_stop_btn.click(stop_and_status, outputs=status_html, show_progress='hidden')
        lock_btn.click(None, js='() => window.mbLock && window.mbLock.lockNow()')
        about_btn.click(None, js='() => window.mbDialog && window.mbDialog.about()')
        quit_btn.click(quit_app, inputs=quit_confirm, outputs=[status_html, status_timer], show_progress='hidden',
                       queue=False,
                       js="() => window.mbDialog.confirm({title: 'Quit Model Breeder?', danger: true, ok: 'Quit app', "
                          "cancel: 'Keep running', body: 'This cancels any running job and shuts the app down completely, "
                          "which frees RAM and VRAM. You will need to start it again.'}).then(ok => ok ? 'yes' : '')")

        with gr.Tabs():
            # ══════════════════════════════════════════════════════════
            # MERGE
            # ══════════════════════════════════════════════════════════
            with gr.Tab('Merge', elem_id='mb-tab-merge') as merge_tab:
                mode_radio = gr.Radio(['Checkpoints', 'LoRA', 'VAE'], value='Checkpoints', show_label=False,
                                      container=False, elem_classes=['mb-seg'], elem_id='mb-mode')
                merge_notice = gr.HTML(ui.empty_models_notice(len(_ck)))

                # ── Checkpoints × Checkpoints ──────────────────────
                with gr.Row(equal_height=False, elem_classes=['mb-panel']) as ckpt_panel:
                    with gr.Column(scale=7, min_width=420):
                        with gr.Accordion('Reuse a recipe from a merged file', open=False, elem_classes=['mb-acc']):
                            gr.HTML('<div class="mb-muted">Pick a file made by this app and its settings (method, strength, '
                                    'block weights, layer rules…) are loaded below so you can tweak and re-run it.</div>')
                            recipe_dd = gr.Dropdown(label='Merged file', choices=[n for n in _gen if n.startswith('[output] ')])
                            recipe_btn = gr.Button('Load recipe', variant='secondary')
                            recipe_notice = gr.HTML('')
                        with _card():
                            _title('Models', 'Pick the checkpoints to combine.')
                            with gr.Row():
                                ckpt_a_dd = gr.Dropdown(label='Model A', choices=_ck, value=(_ck[0] if _ck else None), scale=1)
                                ckpt_b_dd = gr.Dropdown(label='Model B', choices=_ck,
                                                        value=(_ck[1] if len(_ck) > 1 else None), scale=1)
                                merge_refresh_btn = gr.Button('↻', scale=0, elem_classes=['mb-icon', 'mb-ghost'])
                            ckpt_c_dd = gr.Dropdown(label='Model C (required for this method)',
                                                    choices=['(none)'] + _ck, value='(none)', visible=False)
                            merge_arch_html = gr.HTML(arch_notice_html(_ck[0] if _ck else None, _ck[1] if len(_ck) > 1 else None))
                        with _card():
                            _title('Method')
                            method_dd = gr.Dropdown(label='Merge method', choices=[l for l, _ in engine.METHOD_OPTS],
                                                    value=default_method)
                            method_help = gr.HTML(ui.method_help_html(0))
                            alpha_sl = MBSlider(0, 1, value=0.5, step=0.01, label='α  Strength',
                                                 info='0 = all Model A · 1 = all Model B')
                            beta_sl = MBSlider(0, 1, value=0.2, step=0.01, label='β', visible=False)
                            dare_seed_num = gr.Number(value=0, precision=0, label='Random seed', visible=False)
                            preserve_norm_cb = gr.Checkbox(
                                label='Preserve weight strength (recommended for very different models)', value=False,
                                info='Blending two different models shrinks the weights, which can look washed-out. '
                                     'This rescales each blended layer back to the average strength of A and B.')
                        with gr.Accordion('Per-block weights', open=False, elem_classes=['mb-acc']) as bw_acc:
                            gr.HTML('<div class="mb-muted">Control how strongly each part of the network is merged. '
                                    'Leave on <b>All Blocks Equal</b> for a normal merge.</div>')
                            bw_recipe_dd, bw_text, _bw_chart = _bw_editor(
                                engine.CKPT_RECIPES, 'All Blocks Equal (standard full blend)', 'Block weights',
                                descs=engine.CKPT_RECIPE_DESCS)
                            bw_recipe_dd.change(merge_ui_recipe_change, inputs=bw_recipe_dd, outputs=bw_text,
                                                show_progress='hidden')
                            with gr.Accordion('Smart suggestion: compare A and B', open=False, elem_classes=['mb-acc']):
                                gr.HTML('<div class="mb-muted">Reads both models once and shows which blocks differ most. '
                                        'Blocks where they conflict lean toward Model A; blocks where they agree keep the full '
                                        'strength. A starting point to adjust, not a guarantee.</div>')
                                diff_strength_sl = MBSlider(0, 1, value=0.6, step=0.05, label='How strongly to adjust',
                                                             info='0 = no change · 1 = conflicting blocks go as far as 0.25')
                                diff_btn = gr.Button('Analyse A vs B', variant='secondary')
                                diff_html = gr.HTML('')
                                diff_apply_btn = gr.Button('Use these block weights', variant='primary', visible=False)
                                diff_blocks_state = gr.State(None)
                                diff_text_state = gr.State('')
                        with gr.Accordion('Target specific parts (easy)', open=False, elem_classes=['mb-acc']):
                            gr.HTML('<div class="mb-muted">Pick the part you want more or less of from Model B. '
                                    '<b>1.0</b> means the normal merge strength (the α slider), <b>0</b> keeps Model A '
                                    'in that part. Parts you do not list keep the per-block weights. Add several targets '
                                    'if you like — a later one overrides an earlier one, so add a broad part first and '
                                    'a narrower one after it.</div>')
                            with gr.Row():
                                merge_layer_target_dd = gr.Dropdown(label='Part to target', choices=list(LAYER_TARGETS),
                                    value='Main composition — middle block', scale=3)
                                merge_layer_strength_sl = MBSlider(0, 2, value=1, step=0.05,
                                    label='Model B influence', scale=2)
                                merge_layer_add_btn = gr.Button('Add', scale=0, elem_classes=['mb-ghost'])
                            with gr.Accordion('Expert rules', open=False, elem_classes=['mb-acc']):
                                gr.HTML('<div class="mb-muted">The easy choices appear here as editable rules, one per line: '
                                        '<code>pattern = multiplier</code> (a <code>#</code> starts a comment). '
                                        'Later rules override earlier ones. The activity log says how many tensors each rule matched.</div>')
                                merge_layer_rules_tb = gr.Textbox(label='Layer rules', lines=5,
                                    placeholder='model.diffusion_model.middle_block.* = 0.7')
                        with gr.Accordion('Per-block ratios', open=False, visible=False,
                                          elem_classes=['mb-acc']) as ratio_acc:
                            gr.HTML('<div class="mb-muted">Optional: replace α / β with a value per block '
                                    '(a single number, or 20 comma-separated values).</div>')
                            use_alpha_ratio_cb = gr.Checkbox(label='Use a per-block ratio for α', value=False)
                            alpha_ratio_tb = gr.Textbox(label='α block ratio', value='1')
                            use_beta_ratio_cb = gr.Checkbox(label='Use a per-block ratio for β (Sum Twice / Triple Sum)',
                                                            value=False)
                            beta_ratio_tb = gr.Textbox(label='β block ratio', value='1')
                        with gr.Accordion('Advanced', open=False, elem_classes=['mb-acc']):
                            scan_inputs_cb = gr.Checkbox(
                                label='Scan the input files for NaN/Inf before merging',
                                info='Safer, but reads every input file one extra time — minutes on a hard drive. '
                                     'The finished file is always scanned.', value=True)
                            health_cb = gr.Checkbox(
                                label='Check the result against A and B after merging',
                                info='Flags layers that came out much weaker or stronger than both parents, or zeroed. '
                                     'Reads the three files once more.', value=True)
                            gr.HTML('<div class="mb-muted">A prediction-type mismatch aborts the merge (except DARE / '
                                    'XDARE, which are built to bridge them). Change these only for v-prediction models.</div>')
                            with gr.Row():
                                pred_a_dd = gr.Dropdown(label='Model A prediction type',
                                                        choices=['epsilon', 'v-pred'], value='epsilon')
                                pred_b_dd = gr.Dropdown(label='Model B prediction type',
                                                        choices=['epsilon', 'v-pred'], value='epsilon')

                    def _vae_extra():
                        nonlocal_vae['dd'] = gr.Dropdown(label='Bake in a VAE (optional)',
                                                         choices=['(none)'] + _va, value='(none)')
                    nonlocal_vae = {}
                    def _health_panel():
                        with gr.Accordion('Merge health report', open=True, elem_classes=['mb-acc']):
                            nonlocal_vae['health'] = gr.Markdown('*Run a merge to see how it compares with its parents.*',
                                                                elem_classes=['mb-health'])
                    merge_out_state = gr.State('')
                    (out_name_tb, fp16_cb, merge_btn, merge_progress, merge_stop_btn, merge_log,
                     merge_cancel_state) = _run_panel('Merge', 'e.g. my_blend', extra=_vae_extra, after=_health_panel)
                    merge_health_md = nonlocal_vae['health']
                    vae_dd = nonlocal_vae['dd']

                # ── Checkpoint + LoRA ──────────────────────────────
                with gr.Row(equal_height=False, visible=False, elem_classes=['mb-panel']) as lora_panel:
                    with gr.Column(scale=7, min_width=420):
                        with gr.Accordion('Reuse a recipe from a baked file', open=False, elem_classes=['mb-acc']):
                            gr.HTML('<div class="mb-muted">Files made by this baker remember their base, LoRAs, weights and '
                                    'block weights. Pick one to load its recipe, then change what you like and bake again.</div>')
                            lrecipe_dd = gr.Dropdown(label='Baked file', choices=[n for n in _gen if n.startswith('[output] ')])
                            lrecipe_btn = gr.Button('Load recipe', variant='secondary')
                            lrecipe_notice = gr.HTML('')
                        with _card():
                            _title('Base checkpoint', 'The model the LoRAs will be baked into (.safetensors).')
                            with gr.Row():
                                base_ckpt_dd = gr.Dropdown(label='Checkpoint', choices=_ck, scale=1)
                                lora_refresh_btn = gr.Button('↻', scale=0, elem_classes=['mb-icon', 'mb-ghost'])
                            lora_arch_html = gr.HTML('')
                        with _card():
                            _title('LoRAs', 'Four to start; press “Add another LoRA” for more (up to 12). '
                                            'Negative weights subtract a LoRA’s effect.')
                            lora_dds, lora_sls = [], []
                            for i in range(1, 5):
                                with gr.Row():
                                    lora_dds.append(gr.Dropdown(label=f'LoRA {i}', choices=_lo_opts,
                                                                value='(none)', scale=3))
                                    lora_sls.append(MBSlider(-2, 2, value=1.0, step=0.05, label='Weight', scale=2))
                            lora1_dd, lora2_dd, lora3_dd, lora4_dd = lora_dds
                            w1_sl, w2_sl, w3_sl, w4_sl = lora_sls
                            xl_rows, xl_dds, xl_sls = [], [], []
                            for i in range(LORA_BASE_SLOTS + 1, LORA_BASE_SLOTS + LORA_EXTRA_SLOTS + 1):
                                with gr.Row(visible=False, elem_classes=['mb-xlora']) as _xr:
                                    xl_dds.append(gr.Dropdown(label=f'LoRA {i}', choices=_lo_opts, value='(none)', scale=3))
                                    xl_sls.append(MBSlider(-2, 2, value=1.0, step=0.05, label='Weight', scale=2))
                                xl_rows.append(_xr)
                            xl_count = gr.State(0)
                            with gr.Row():
                                lora_add_btn = gr.Button('+ Add another LoRA', variant='secondary', size='sm',
                                                         elem_classes=['mb-add-lora'])
                                lora_rm_btn = gr.Button('Remove last', variant='secondary', size='sm', visible=False,
                                                        elem_classes=['mb-rm-lora'])
                            xl_flat = [c for pair in zip(xl_dds, xl_sls) for c in pair]
                        with gr.Accordion('LoRA quality tools', open=False, elem_classes=['mb-acc']):
                            gr.HTML('<div class="mb-muted">Look inside the LoRAs <b>before</b> you bake: where each one acts, '
                                    'how strong it really is, and whether several LoRAs fight each other. Nothing is '
                                    'written. The figures are rules of thumb for “gentle / strong / very strong”, not '
                                    'guarantees — your eyes decide.</div>')
                            lora_analyse_btn = gr.Button('Analyse LoRAs', variant='secondary')
                            lora_report_view = gr.HTML('')
                            lora_pred_view = gr.HTML('')
                            with gr.Row():
                                lora_suggest_btn = gr.Button('Suggest strength', variant='secondary',
                                                             elem_classes=['mb-ghost'])
                                lora_equalise_btn = gr.Button('Equalise stack', variant='secondary',
                                                              elem_classes=['mb-ghost'])
                            lora_tools_notice = gr.HTML('')
                            lora_resolve_cb = gr.Checkbox(
                                label='Resolve clashes automatically when baking (2+ LoRAs)', value=False,
                                info='Re-checks the LoRAs just before baking and turns the weaker one down in blocks '
                                     'where they push in opposite directions.')
                            lora_check_cb = gr.Checkbox(
                                label='Check the result for overcooking after baking', value=True,
                                info='Compares the baked file with its base and flags burnt or saturated weights.')
                            lora_rep_state = gr.State(None)
                        with gr.Accordion('Preview strengths', open=False, elem_classes=['mb-acc']):
                            gr.HTML('<div class="mb-muted">Bakes the LoRAs at a few strengths (one temporary file at a time, '
                                    'deleted right after) and generates one image of each with the <b>same seed</b> using the '
                                    'prompt and settings from the Generate tab, next to the plain base. Slow on a big '
                                    'checkpoint, but it saves a full bake of the wrong strength.</div>')
                            lora_mults_tb = gr.Textbox(label='Strength multipliers (of your LoRA weights)',
                                                       value='0.4, 0.7, 1.0', info='1 to 4 values, e.g. 0.4, 0.7, 1.0')
                            with gr.Row():
                                lora_prev_btn = gr.Button('Preview strengths', variant='secondary', scale=3)
                                lora_prev_stop_btn = gr.Button('Stop', size='sm', scale=1, min_width=70,
                                                               elem_classes=['mb-ghost', 'mb-stop'])
                            lora_prev_progress = gr.HTML('')
                            lora_prev_gallery = gr.Gallery(show_label=False, columns=2, height=None, object_fit='contain',
                                                           elem_classes=['mb-gallery', 'mb-cmp'], preview=False)
                            lora_prev_log = gr.Textbox(label='Preview log', lines=4, max_lines=12, interactive=False,
                                                       elem_classes=['mb-log'], autoscroll=False)
                        with gr.Accordion('Strength & per-block weights', open=False, elem_classes=['mb-acc']):
                            with gr.Row():
                                unet_w_sl = MBSlider(0, 2, value=1.0, step=0.05, label='UNet multiplier')
                                te_w_sl = MBSlider(0, 2, value=1.0, step=0.05, label='Text-encoder multiplier')
                            lora_bw_recipe_dd, lora_bw_text, _lbw_chart = _bw_editor(
                                engine.LORA_RECIPES, 'All Blocks Equal (standard bake)', 'Block weights')
                            lora_bw_recipe_dd.change(lora_ui_recipe_change, inputs=lora_bw_recipe_dd,
                                                     outputs=lora_bw_text, show_progress='hidden')
                        with gr.Accordion('Target specific parts (easy)', open=False, elem_classes=['mb-acc']):
                            gr.HTML('<div class="mb-muted">Each pick <b>sets</b> that part to the chosen strength '
                                    '(<b>1.0</b> normal, <b>0</b> skips it); parts you do not list keep the per-block '
                                    'weights. To apply the LoRA to <i>one</i> part only: add “Whole image model — UNet” '
                                    'and “Prompt understanding — text encoder” at <b>0</b> first, then add the part you '
                                    'want at <b>1</b>.</div>')
                            with gr.Row():
                                lora_layer_target_dd = gr.Dropdown(label='Part to target', choices=list(LAYER_TARGETS),
                                    value='Fine detail — output blocks', scale=3)
                                lora_layer_strength_sl = MBSlider(0, 2, value=1, step=0.05,
                                    label='LoRA influence', scale=2)
                                lora_layer_add_btn = gr.Button('Add', scale=0, elem_classes=['mb-ghost'])
                            with gr.Accordion('Expert rules', open=False, elem_classes=['mb-acc']):
                                gr.HTML('<div class="mb-muted">The easy choices appear here as editable rules, one per line: '
                                        '<code>pattern = multiplier</code> (a <code>#</code> starts a comment). '
                                        'Later rules override earlier ones. The activity log says how many tensors each rule matched.</div>')
                                lora_layer_rules_tb = gr.Textbox(label='Layer rules', lines=5,
                                    placeholder='model.diffusion_model.output_blocks.* = 0.6')
                        with gr.Accordion('Final blend with the original base', open=False, elem_classes=['mb-acc']):
                            gr.HTML('<div class="mb-muted">Pull selected blocks back toward the untouched base: '
                                    '<code>result = base × (1 − w) + baked × w</code>.</div>')
                            final_blend_cb = gr.Checkbox(label='Enable final blend', value=False)
                            blend_bw_text = gr.Textbox(
                                label='Blend weights (20 values)',
                                value='0,0,0,0.2,0.2,0.2,0.2,0,0,0,0.2,0.2,0.2,0.2,0.1,0.8,0.8,0.8,0.8,0.8')
                    _lora_after = {}

                    def _lora_check_panel():
                        with gr.Accordion('Bake check', open=True, elem_classes=['mb-acc']):
                            _lora_after['check'] = gr.HTML(ui.lora_check_html(None))
                    (lora_out_name_tb, lora_fp16_cb, lora_bake_btn, lora_progress, lora_stop_btn, lora_log,
                     lora_cancel_state) = _run_panel('Bake into checkpoint', 'e.g. my_model_with_style',
                                                     after=_lora_check_panel)
                    lora_check_view = _lora_after['check']

                # ── VAE ────────────────────────────────────────────
                with gr.Row(equal_height=False, visible=False, elem_classes=['mb-panel']) as vae_panel:
                    with gr.Column(scale=7, min_width=420):
                        with _card():
                            _title('Bake a VAE', 'Adds a standalone VAE to a checkpoint that ships without one.')
                            with gr.Row():
                                vae_ckpt_dd = gr.Dropdown(label='Checkpoint', choices=_ck, scale=1)
                                vae_vae_dd = gr.Dropdown(label='VAE to bake in', choices=_va, scale=1)
                                vae_refresh_btn = gr.Button('↻', scale=0, elem_classes=['mb-icon', 'mb-ghost'])
                            vae_replace_cb = gr.Checkbox(label='Replace the checkpoint’s existing VAE, if it has one',
                                                         value=False)
                    (vae_out_name_tb, vae_fp16_cb, vae_bake_btn, vae_progress, vae_stop_btn, vae_log,
                     vae_cancel_state) = _run_panel('Bake VAE', 'e.g. my_model_vae', log_rows=8)

            # ══════════════════════════════════════════════════════════
            # GENERATE
            # ══════════════════════════════════════════════════════════
            with gr.Tab('Generate', elem_id='mb-tab-generate') as gen_tab:
                # per browser session; the engine keeps ONE model in memory, and delete_callback is the safety net
                # that frees it when Gradio finally discards a closed session's state
                gen_session_state = gr.State(None, delete_callback=_unload_when_idle)
                with gr.Tabs(selected='gen_sub_gen', elem_classes=['mb-subtabs']) as gen_subtabs:
                    with gr.Tab('Generator', id='gen_sub_gen', elem_id='mb-sub-generator'):
                        with gr.Row(equal_height=False, elem_classes=['mb-panel']):
                            # ---- canvas (sticky) ----
                            with gr.Column(scale=6, min_width=380, elem_classes=['mb-sticky']):
                                with _card():
                                    gen_progress = gr.HTML('')      # the blurred live stage while running; a caption afterwards
                                    gen_gallery = gr.Gallery(show_label=False, columns=2, height=None, object_fit='contain',
                                                             elem_classes=['mb-gallery'], preview=False)
                                with gr.Accordion('Activity log', open=False, elem_classes=['mb-acc']):
                                    gen_log = gr.Textbox(show_label=False, lines=8, max_lines=20, interactive=False,
                                                         elem_classes=['mb-log'], autoscroll=False)
                                gen_cancel_state = gr.State(None)
                            # ---- controls ----
                            with gr.Column(scale=5, min_width=340):
                                with _card():
                                    _title('Model')
                                    arch_dd = gr.Dropdown(label='Architecture', choices=ARCH_CHOICES, value='auto')
                                    arch_notes_md = gr.Markdown(visible=False, elem_classes=['mb-muted'])
                                    with gr.Row():
                                        gen_ckpt_dd = gr.Dropdown(label='Checkpoint', choices=_gen, scale=1, visible=True)
                                        gen_refresh_btn = gr.Button('↻', scale=0, elem_classes=['mb-icon', 'mb-ghost'])
                                    gen_tf_dd = gr.Dropdown(
                                        label='Model file', choices=[NO_PART], value=NO_PART, visible=False,
                                        allow_custom_value=True,
                                        info='Your downloaded, merged or baked model. You can also paste a full path.')
                                    gen_te_dd = gr.Dropdown(
                                        label='Text encoder', choices=[NO_PART], value=NO_PART, visible=False,
                                        allow_custom_value=True,
                                        info='A local file from input/text_encoders, or a pasted full path.')
                                    gen_vae_dd = gr.Dropdown(
                                        label='VAE', choices=[NO_PART], value=NO_PART, visible=False, allow_custom_value=True,
                                        info='A local file from input/vae, or a pasted full path.')
                                    gen_sched_dd = gr.Dropdown(label='Scheduler', choices=list(engine.SCHED_MAP),
                                                               value='DPM++ 2M Karras')
                                    gen_perf_dd = gr.Dropdown(
                                        label='Speed / memory', choices=list(engine.PERF_MODES), value=engine.PERF_AUTO,
                                        info='Auto is right for most cards. Pick Low VRAM if you hit out-of-memory errors.')
                                    gr.HTML(f'<div class="mb-muted">{engine.PERF_HELP}</div>')
                                    gen_model_status = gr.HTML(ui.model_status_html())
                                    with gr.Row():
                                        gen_load_btn = gr.Button('Load model', variant='secondary', scale=3)
                                        gen_load_stop_btn = gr.Button('Stop', size='sm', scale=1, min_width=70,
                                                                      elem_classes=['mb-ghost', 'mb-stop'])
                                    gen_load_cancel_state = gr.State(None)
                                with _card():
                                    _title('Prompt')
                                    pos_prompt = gr.Textbox(label='Prompt', lines=3, placeholder='Describe the image…',
                                                            value='masterpiece, best quality, highly detailed')
                                    neg_prompt = gr.Textbox(label='Negative prompt', lines=2,
                                                            value='lowres, bad anatomy, worst quality, low quality, '
                                                                  'jpeg artifacts, watermark',
                                                            info='Not every architecture uses this.')
                                with _card():
                                    _title('Settings')
                                    res_dd = gr.Radio(label='Size', choices=RES_TILES, value=RES_1_SD15,
                                                      elem_classes=['mb-ratios'])
                                    with gr.Row():
                                        steps_sl = MBSlider(1, 150, value=28, step=1, label='Steps')
                                        cfg_sl = MBSlider(0, 30, value=7.0, step=0.5, label='CFG scale')
                                    with gr.Accordion('More options', open=False, elem_classes=['mb-acc']):
                                        with gr.Row():
                                            width_num = gr.Number(value=512, precision=0, label='Width')
                                            height_num = gr.Number(value=512, precision=0, label='Height')
                                        with gr.Row():
                                            seed_num = gr.Number(value=-1, precision=0, label='Seed (−1 = random)')
                                            n_images_sl = MBSlider(1, 8, value=1, step=1, label='Images')
                                        clip_skip_sl = MBSlider(1, 12, value=1, step=1, label='Clip skip',
                                                                 info='SD1.5 and SDXL family. On SDXL, Pony and Illustrious 1 and 2 '
                                                                      'look the same (as in Forge)')
                                        gr.HTML('<div class="mb-muted">Values are clamped to a safe range before '
                                                'generation, so a stray huge number can’t crash the app.</div>')
                                    with gr.Row():
                                        gen_btn = gr.Button('Generate', variant='primary', interactive=False,
                                                            elem_classes=['mb-run'], scale=3)
                                        gen_stop_btn = gr.Button('Stop', size='sm', scale=1, min_width=70,
                                                                 elem_classes=['mb-ghost', 'mb-stop'])
                                with gr.Accordion('Compare checkpoints (same prompt and seed)', open=False, elem_classes=['mb-acc']):
                                    gr.HTML('<div class="mb-muted">Generates one image per checkpoint with the prompt and settings above and '
                                            'the <b>same seed</b>, so you can see whether the merge beats its parents. Models load one at a '
                                            'time (and your currently loaded model is unloaded). After a merge these are filled in for you.</div>')
                                    cmp_a_dd = gr.Dropdown(label='Model A', choices=_gen)
                                    cmp_b_dd = gr.Dropdown(label='Model B', choices=_gen)
                                    cmp_m_dd = gr.Dropdown(label='Merged model', choices=_gen)
                                    with gr.Row():
                                        cmp_btn = gr.Button('Compare', variant='secondary', scale=3)
                                        cmp_stop_btn = gr.Button('Stop', size='sm', scale=1, min_width=70,
                                                                 elem_classes=['mb-ghost', 'mb-stop'])
                                    cmp_progress = gr.HTML('')
                                    cmp_gallery = gr.Gallery(show_label=False, columns=3, height=None, object_fit='contain',
                                                             elem_classes=['mb-gallery', 'mb-cmp'], preview=False)
                                    cmp_log = gr.Textbox(label='Compare log', lines=4, max_lines=12, interactive=False,
                                                         elem_classes=['mb-log'], autoscroll=False)
                    with gr.Tab('Gallery', id='gen_sub_gal', elem_id='mb-sub-gallery') as gal_tab:
                        gal_paths = gr.State([])
                        gal_sel = gr.State(None)
                        with gr.Row(equal_height=False, elem_classes=['mb-panel']):
                            with gr.Column(scale=6, min_width=380):
                                with _card():
                                    with gr.Row():
                                        gal_note = gr.HTML('', elem_classes=['mb-grow'])
                                        gal_refresh_btn = gr.Button('↻ Refresh', scale=0, min_width=150, size='sm',
                                                                    elem_classes=['mb-ghost'])
                                    gal_grid = gr.Gallery(show_label=False, columns=4, height=None, object_fit='cover',
                                                          elem_classes=['mb-gallery', 'mb-gal-grid'], preview=False,
                                                          allow_preview=False)
                            with gr.Column(scale=5, min_width=340, elem_classes=['mb-sticky']):
                                with _card():
                                    _title('Picture details')
                                    gal_view = gr.Image(show_label=False, interactive=False, type='pil', height=360)
                                    gal_meta = gr.HTML(_GAL_EMPTY)
                                    gal_use_btn = gr.Button('Use these settings in the Generator', variant='secondary')

            # ══════════════════════════════════════════════════════════
            # QUANTIZE
            # ══════════════════════════════════════════════════════════
            with gr.Tab('Quantize', elem_id='mb-tab-quantize') as quant_tab:
                with gr.Row(equal_height=False, elem_classes=['mb-panel']):
                    with gr.Column(scale=7, min_width=420):
                        with _card():
                            _title('Quantize & convert', 'BF16, FP8, NVFP4, INT4, INT8 — each says what can load it.')
                            quant_action_dd = gr.Dropdown(label='Action', choices=QUANT_ACTIONS,
                                                          value='FP8 E4M3 scaled (ComfyUI-style layout)')
                            quant_ckpt_dd = gr.Dropdown(label='Source checkpoint', choices=_gen,
                                                        info='Input and merge-output checkpoints only.')
                            quant_archive_dd = gr.Dropdown(label='Quantized archive to restore', choices=_quant,
                                                           visible=False)
                            quant_keep_cb = gr.Checkbox(
                                label='Keep sensitive layers in 16-bit', value=True,
                                info='Norms, embeddings, first/last layers and the VAE stay 16-bit. Turn off only to squeeze '
                                     'the last few percent.')
                            quant_help = gr.HTML(quant_help_html('FP8 E4M3 scaled (ComfyUI-style layout)'))
                    with gr.Column(scale=4, min_width=320, elem_classes=['mb-sticky']):
                        with _card():
                            _title('Output')
                            quant_out_name_tb = gr.Textbox(label='File name', placeholder='Leave blank for an automatic name',
                                                           info='Saved under output/checkpoints or output/quantized.')
                            quant_run_btn = gr.Button('Run conversion', variant='primary', elem_classes=['mb-run'])
                            quant_progress = gr.HTML('')
                            quant_stop_btn = gr.Button('Stop', size='sm', elem_classes=['mb-ghost', 'mb-stop'])
                        with gr.Accordion('Activity log', open=False, elem_classes=['mb-acc']):
                            quant_log = gr.Textbox(show_label=False, lines=12, max_lines=24, interactive=False,
                                                   elem_classes=['mb-log'], autoscroll=False)
                        quant_cancel_state = gr.State(None)

            # ══════════════════════════════════════════════════════════
            # LIBRARY
            # ══════════════════════════════════════════════════════════
            with gr.Tab('Library', elem_id='mb-tab-library') as lib_tab:
                with gr.Tabs(elem_classes=['mb-subtabs']):
                  with gr.Tab('My files', id='lib_sub_files', elem_id='mb-sub-files'):
                    with gr.Row(equal_height=False, elem_classes=['mb-panel']):
                        with gr.Column(scale=4, min_width=340):
                            with _card():
                                _title('Add files', 'Drop checkpoints, LoRAs or VAEs. They are sorted by what they '
                                                    'contain, and nothing is ever overwritten.')
                                upload_widget = gr.File(label='Drop files here', file_count='multiple',
                                                        elem_classes=['mb-drop'], height=170)
                                upload_dest_dd = gr.Dropdown(label='Save to', choices=list(UPLOAD_DESTINATIONS),
                                                             value='Auto-detect (recommended)')
                                gr.HTML(f'<div class="mb-muted">Workspace folder<br><code>{html.escape(str(DATA_DIR))}</code></div>')
                            with _card():
                                _title('Inspect a checkpoint', 'Reads the recipe embedded in files this app made. '
                                                               'Read-only.')
                                with gr.Row():
                                    meta_dd = gr.Dropdown(label='Checkpoint', choices=_meta, scale=1)
                                    meta_refresh_btn = gr.Button('↻', scale=0, elem_classes=['mb-icon', 'mb-ghost'])
                                meta_read_btn = gr.Button('Inspect', variant='secondary')
                                meta_md = gr.Markdown()
                        with gr.Column(scale=6, min_width=380):
                            with _card():
                                with gr.Row():
                                    _title('Your files')
                                    lib_refresh_btn = gr.Button('Refresh', size='sm', scale=0, min_width=90,
                                                                variant='secondary')
                                lib_html = gr.HTML(library_view())
                            with _card():
                                _title('Delete files', 'Pick files to remove from your workspace. This cannot be undone, '
                                                       'and you are asked to confirm first.')
                                lib_del_dd = gr.Dropdown(label='Files to delete', choices=lib_delete_choices(), value=[],
                                                         multiselect=True, filterable=True,
                                                         info='Type to filter by name. Only files inside your workspace folders are listed.')
                                lib_del_btn = gr.Button('Delete selected files…', variant='stop')
                                lib_del_notice = gr.HTML('', padding=False)
                                lib_del_confirm = gr.Textbox(visible=False, value='')
                                gr.HTML('<button type="button" class="mb-oneclick-off">Ask again before one-click delete</button>',
                                        padding=False)
                                lib_one_tb = gr.Textbox(value='', show_label=False, elem_id='mb-lib-one', elem_classes=['mb-bridge'])
                                lib_one_btn = gr.Button('delete', elem_id='mb-lib-one-btn', elem_classes=['mb-bridge'])
                  with gr.Tab('Download hub', id='lib_sub_download', elem_id='mb-sub-download'):
                    with gr.Row(equal_height=False, elem_classes=['mb-panel']):
                        with gr.Column(scale=6, min_width=380):
                            with _card():
                                _title('Download a model', 'Paste a Civitai model page or download link (.com or .red), '
                                                           'a Hugging Face file link, or any direct https link.')
                                hub_link_tb = gr.Textbox(label='Link', placeholder='https://civitai.com/models/…',
                                                         max_lines=1)
                                hub_dest_dd = gr.Dropdown(label='Save to', choices=list(HUB_DESTINATIONS),
                                                          value='Auto-detect (recommended)')
                                with gr.Row():
                                    hub_go_btn = gr.Button('Download', variant='primary')
                                    hub_stop_btn = gr.Button('Stop', variant='stop', scale=0, min_width=110, elem_classes=['mb-stop'])
                                hub_prog = gr.HTML('', padding=False)
                                hub_notice = gr.HTML('', padding=False)
                                hub_discard_btn = gr.Button('Remove unfinished downloads', size='sm',
                                                            variant='secondary')
                        with gr.Column(scale=4, min_width=320):
                            with _card():
                                _title('API keys', 'Needed for mature, early-access or gated models. A key is only '
                                                   'ever sent to the site it belongs to.')
                                hub_civ_tb = gr.Textbox(label='Civitai API key', type='password', max_lines=1,
                                                        placeholder='Leave empty to use the saved one')
                                hub_hf_tb = gr.Textbox(label='Hugging Face token', type='password', max_lines=1,
                                                       placeholder='Leave empty to use the saved one')
                                with gr.Row():
                                    hub_save_btn = gr.Button('Save keys on this computer', size='sm')
                                    hub_forget_btn = gr.Button('Forget saved keys', size='sm', variant='secondary')
                                hub_keys_html = gr.HTML(hub_keys_status(), padding=False)
                                hub_keys_notice = gr.HTML('', padding=False)
                                gr.HTML('<div class="mb-muted">Saved keys are stored as plain text in <code>api_keys.json</code> '
                                        'in your data folder. Do not share that folder.</div>', padding=False)

            # ══════════════════════════════════════════════════════════
            # SETTINGS  (cosmetic; applied instantly in the browser — see settings.py)
            # ══════════════════════════════════════════════════════════
            with gr.Tab('Settings', elem_id='mb-tab-settings'):
                settings_state = gr.Textbox(visible=False, value='')
                with gr.Tabs(elem_classes=['mb-subtabs']):
                  with gr.Tab('General', elem_id='mb-set-tab-general'):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=6, min_width=380):
                            with _card():
                                _title('Resource mode', 'How much of this PC the app may use. Also in the header.')
                                set_res = gr.Radio(resources.LABELS, value=resources.label_for(resources.current()),
                                                   label='Mode', elem_id='mb-set-resmode')
                                res_info = gr.HTML(resources.info_html())
                            with _card():
                                _title('Memory (RAM)', 'For PCs with little memory, or when the app feels heavy.')
                                mem_low = gr.Checkbox(value=False, label='Reduce heavy RAM use',
                                                      info='Gives memory back to Windows while merging, baking and quantizing, and '
                                                           'when a job ends. The results are the same; it can be a little slower.')
                                mem_idle = gr.Dropdown(choices=list(devicecare.IDLE_LABELS.values()), value='After 10 minutes',
                                                       label='Unload the image model when idle', visible=False, filterable=False,
                                                       info='Frees the model you loaded in Generate if you have not used it for this '
                                                            'long. Load it again with one click.')
                            with _card():
                                _title('Appearance', 'Changes apply instantly and are remembered. Nothing you typed is lost.')
                                set_theme = gr.Radio(settings.THEMES, value='System', label='Theme mode',
                                                     info='System follows your device; Light and Dark are fixed.')
                                set_accent = gr.Radio(list(settings.ACCENTS) + ['Custom'], value='Indigo', label='Accent colour')
                                set_mode_accent = gr.Checkbox(value=True, label='Colour the interface by resource mode',
                                                              info='Eco is green, Balanced indigo, Turbo amber, Extreme red. '
                                                                   'Untick to always use the accent colour chosen above.')
                                set_custom = gr.ColorPicker(value=settings.DEFAULTS['custom_accent'],
                                                            label='Custom accent (used when "Custom" is selected)')
                                set_shape = gr.Radio(settings.SHAPES, value='Default', label='Corners')
                                set_lang = gr.Dropdown(choices=[(name, code) for code, name in i18n.LANGUAGES.items()], value='en',
                                                       label='Language', filterable=False,
                                                       info='Interface language. Text without a translation stays in English.')
                            with _card():
                                _title('Text and layout')
                                set_text = gr.Radio(settings.TEXT_SIZES, value='Default', label='Text size')
                                set_font = gr.Radio(settings.FONTS, value='Default', label='Font')
                                set_width = gr.Radio(settings.WIDTHS, value='Default', label='Page width')
                        with gr.Column(scale=6, min_width=380):
                            with _card():
                                _title('Device Care', 'Protect your SSD: see what the app writes, and pace it if you want.')
                                care_html = gr.HTML(devicecare.html_card())
                                care_track = gr.Checkbox(value=True, label='Keep a log of the model data this app writes')
                                care_pace = gr.Radio(list(devicecare.PACE_LABELS.values()), value='Off', label='Write pacing',
                                                     info='Caps how fast model files are written. Slower, gentler on the drive '
                                                          'and the rest of the PC; the same amount of data is written.')
                                care_custom = MBSlider(10, 500, value=80, step=10, label='Custom pacing speed (MB/s)',
                                                        info='Used when Write pacing is Custom.')
                                care_budget = gr.Number(value=0, minimum=0, maximum=100000, label='Daily write budget (GB, 0 = off)',
                                                        info='Warns before a merge that would pass it. Never blocks anything.')
                                care_ram = gr.Checkbox(value=True, label='Warn when free RAM is low',
                                                       info='When RAM runs out Windows writes memory to the page file on the SSD.')
                                gr.HTML(devicecare.EXPLAIN_HTML)
                                care_last = gr.State('')
                                care_timer = gr.Timer(3)
                            with _card():
                                _title('Header', 'Tick what you want to see in the top bar.')
                                set_header = gr.CheckboxGroup(settings.HEADER_ITEMS, value=list(settings.HEADER_ITEMS),
                                                              label='Show in header')
                                set_sticky = gr.Checkbox(value=True, label='Keep the header visible while scrolling')
                            with _card():
                                _title('Motion and start-up')
                                set_motion = gr.Checkbox(value=False, label='Reduce animations',
                                                         info='Turns off transitions and the animated splash.')
                                set_splash = gr.Checkbox(value=True, label='Show the start-up splash screen')
                                set_reset = gr.Button('Reset all settings to default', variant='secondary')
                            with _card():
                                _title('Notification sound', 'A short chime when something finishes or needs your attention.')
                                set_sound = gr.Checkbox(value=True, label='Play a sound with notifications')
                                set_volume = gr.Radio(['Soft', 'Normal', 'Loud'], value='Normal', label='Volume')
                                gr.HTML('<button type="button" class="mb-sound-test">Play the sound</button>', padding=False)
                            with _card():
                                _title('Shortcuts with icons',
                                       'A .bat file cannot carry an icon (a Windows rule), but a shortcut can. This creates '
                                       'shortcuts with the Model Breeder icons next to the launchers.')
                                sc_desktop = gr.Checkbox(value=False, label='Also put one on the Desktop')
                                sc_btn = gr.Button('Create shortcuts', variant='secondary')
                                sc_note = gr.HTML('')
                                gr.HTML('<div class="mb-muted">Saved in this browser and in '
                                        f'<code>{html.escape(settings.FILE_NAME)}</code> inside your data folder.</div>')
                    with _card():
                        _title('Security', 'Ask for a passcode, password or numpad pattern before anyone can open the app.')
                        sec_status = gr.HTML(security_status_html())
                        with gr.Group(visible=False, elem_classes=['mb-sec-grp']) as sec_cur_grp:
                            gr.HTML('<div class="mb-muted"><b>To change or turn off the lock, confirm the current one first.</b></div>')
                            sec_cur_text = gr.Textbox(label='Current secret', type='password', max_lines=1)
                            sec_cur_pad = gr.HTML('<div class="mb-muted">Current pattern</div>'
                                                  '<div class="mb-pad-host" id="mb-pad-cur"></div>', visible=False)
                        sec_method = gr.Radio(SEC_METHODS, value=SEC_OFF, label='Lock method',
                                              info='Off needs no secret. Passcode = digits, Password = any text, '
                                                   'Pattern = numbers on a keypad-style pad (7 8 9 / 4 5 6 / 1 2 3).')
                        with gr.Group(visible=False, elem_classes=['mb-sec-grp']) as sec_code_grp:
                            sec_code = gr.Textbox(label='New passcode (4 to 16 digits)', type='password', max_lines=1,
                                                  max_length=16)
                            sec_code2 = gr.Textbox(label='Repeat the passcode', type='password', max_lines=1, max_length=16)
                        with gr.Group(visible=False, elem_classes=['mb-sec-grp']) as sec_pw_grp:
                            sec_pw = gr.Textbox(label='New password (6 to 128 characters)', type='password', max_lines=1,
                                                max_length=128)
                            sec_pw2 = gr.Textbox(label='Repeat the password', type='password', max_lines=1, max_length=128)
                        with gr.Group(visible=False, elem_classes=['mb-sec-grp']) as sec_pat_grp:
                            gr.HTML('<div class="mb-muted">Draw with the mouse or finger, or click the pad and type the numbers '
                                    '(4 to 9 different digits). Do it twice.</div>'
                                    '<div class="mb-pad-host" id="mb-pad-new"></div>'
                                    '<div class="mb-muted" style="margin-top:10px">Repeat the pattern</div>'
                                    '<div class="mb-pad-host" id="mb-pad-new2"></div>')
                        sec_idle = gr.Dropdown(SEC_IDLE_LABELS, value='Never', label='Lock automatically after',
                                               info='Idle time with no clicks or keys. Never interrupts a running job.')
                        sec_pat_new = gr.Textbox(visible=False)
                        sec_pat_new2 = gr.Textbox(visible=False)
                        sec_pat_cur = gr.Textbox(visible=False)
                        with gr.Row():
                            sec_save = gr.Button('Save lock settings', variant='primary')
                            sec_now = gr.Button('Lock now', variant='secondary', elem_classes=['mb-lock-btn'])
                        sec_msg = gr.HTML('')
                        gr.HTML('<div class="mb-muted">Stored as a salted hash in <code>security.json</code> in your data folder — '
                                'the secret itself is never saved. Wrong guesses cause longer and longer waits. Forgot it? '
                                'Run <code>python app.py --reset-lock</code> on the machine that runs the app.</div>')
                    _set_form = [set_theme, set_accent, set_custom, set_shape, set_text, set_font, set_width,
                                 set_header, set_sticky, set_motion, set_splash, set_lang, set_mode_accent,
                                 set_sound, set_volume]
                  with gr.Tab('Updates', elem_id='mb-set-tab-updates') as upd_tab:
                    with _card():
                        _title('Updates', 'The newest version, and every release since the first one. Click a version to read its notes.')
                        gr.HTML('<div id="mb-rel-host" class="mb-rel-host"><div class="mb-rel-empty">Loading releases…</div></div>')
                upd_tab.select(None, js='() => { if (window.mbReleases) window.mbReleases.load(false); }', show_progress='hidden')

        # ═════════════════════════════ wiring ═════════════════════════════
        # -- settings: applied in the browser (js), then mirrored to <data dir>/ui_settings.json
        for _c in _set_form:
            _c.input(None, inputs=_set_form, outputs=settings_state, show_progress='hidden',
                     js='(...v) => window.mbSettings.fromForm(v)'
                     ).then(save_ui_settings, inputs=settings_state, show_progress='hidden', queue=False)
        set_reset.click(None, outputs=_set_form + [settings_state], show_progress='hidden',
                        js='() => window.mbSettings.reset()'
                        ).then(save_ui_settings, inputs=settings_state, show_progress='hidden', queue=False)
        demo.load(load_ui_settings, outputs=settings_state, show_progress='hidden', queue=False
                  ).then(None, inputs=settings_state, outputs=_set_form, show_progress='hidden',
                         js='(j) => window.mbSettings.adopt(j)')

        # -- resource mode: one value, two selectors. The js half updates this page (accent colour, animations) at once.
        _mode_js = '(m) => { try { window.mbSettings.setMode(String(m).toLowerCase()); } catch (e) {} return m; }'
        _mode_out = [res_mode_hdr, set_res, res_info, status_timer]
        for _r in (res_mode_hdr, set_res):
            _r.input(on_res_mode, inputs=_r, outputs=_mode_out, show_progress='hidden', queue=False, js=_mode_js)
        demo.load(load_res_mode, outputs=_mode_out, show_progress='hidden', queue=False
                  ).then(None, inputs=res_mode_hdr, show_progress='hidden',
                         js='(m) => { try { window.mbSettings.setMode(String(m).toLowerCase()); } catch (e) {} }')
        # -- device care
        _care_in = [care_track, care_pace, care_custom, care_budget, care_ram]
        for _c in _care_in:
            _c.input(on_care, inputs=_care_in, outputs=care_html, show_progress='hidden', queue=False)
        demo.load(load_care, outputs=_care_in + [care_html], show_progress='hidden', queue=False)
        for _c in (mem_low, mem_idle):
            _c.input(on_mem, inputs=[mem_low, mem_idle], outputs=mem_idle, show_progress='hidden', queue=False)
        demo.load(load_mem, outputs=[mem_low, mem_idle], show_progress='hidden', queue=False)
        care_timer.tick(care_tick, inputs=care_last, outputs=[care_html, care_last], show_progress='hidden', queue=False,
                        concurrency_limit=None)

        # -- security: server-side lock (the gate lives in security.LockGate; this form only edits it)
        _sec_load_out = [sec_status, sec_method, sec_cur_grp, sec_cur_text, sec_cur_pad, sec_idle]
        demo.load(sec_load, outputs=_sec_load_out, show_progress='hidden', queue=False
                  ).then(sec_groups, inputs=sec_method, outputs=[sec_code_grp, sec_pw_grp, sec_pat_grp],
                         show_progress='hidden', queue=False)
        sec_method.change(sec_groups, inputs=sec_method, outputs=[sec_code_grp, sec_pw_grp, sec_pat_grp],
                          show_progress='hidden', queue=False)
        _sec_in = [sec_method, sec_code, sec_code2, sec_pw, sec_pw2, sec_pat_new, sec_pat_new2, sec_cur_text,
                   sec_pat_cur, sec_idle]
        sec_save.click(
            None, inputs=_sec_in, outputs=[sec_msg, sec_code, sec_code2, sec_pw, sec_pw2, sec_cur_text],
            show_progress='hidden',
            js="(m,c,c2,p,p2,a,b,ct,cp,idle) => window.mbLock.apply([m,c,c2,p,p2,window.mbPad.get('mb-pad-new'),"
               "window.mbPad.get('mb-pad-new2'),ct,window.mbPad.get('mb-pad-cur'),idle])"
        ).then(sec_after, outputs=[sec_status, sec_cur_grp, sec_cur_text, sec_cur_pad, sec_idle],
               show_progress='hidden', queue=False
               ).then(None, show_progress='hidden',
                      js="() => { if (window.__mbLastOk) ['mb-pad-new','mb-pad-new2','mb-pad-cur'].forEach(id => window.mbPad.clear(id)); }")
        sec_now.click(None, js='() => window.mbLock && window.mbLock.lockNow()')

        # -- mode switch (Checkpoints | LoRA | VAE)
        def _switch_mode(m):
            return (gr.update(visible=m == 'Checkpoints'), gr.update(visible=m == 'LoRA'),
                    gr.update(visible=m == 'VAE'))
        mode_radio.change(_switch_mode, inputs=mode_radio, outputs=[ckpt_panel, lora_panel, vae_panel],
                          show_progress='hidden')

        # -- method-aware controls
        method_dd.change(on_method_change, inputs=method_dd,
                         outputs=[ckpt_c_dd, beta_sl, dare_seed_num, method_help, bw_acc, ratio_acc],
                         show_progress='hidden')
        method_dd.change(preserve_norm_visibility, inputs=method_dd, outputs=preserve_norm_cb, show_progress='hidden')

        # -- smart block-weight suggestion, recipe reuse
        for _dd in (ckpt_a_dd, ckpt_b_dd, ckpt_c_dd):
            _dd.change(arch_notice_html, inputs=[ckpt_a_dd, ckpt_b_dd, ckpt_c_dd], outputs=merge_arch_html,
                       show_progress='hidden')
        base_ckpt_dd.change(arch_notice_html, inputs=base_ckpt_dd, outputs=lora_arch_html, show_progress='hidden')
        sc_btn.click(do_make_shortcuts, inputs=sc_desktop, outputs=sc_note, show_progress='hidden')
        diff_btn.click(do_analyze, inputs=[ckpt_a_dd, ckpt_b_dd, diff_strength_sl],
                       outputs=[diff_html, diff_blocks_state, diff_text_state, diff_btn, diff_apply_btn],
                       show_progress='hidden')
        diff_strength_sl.release(refresh_suggestion, inputs=[diff_blocks_state, diff_strength_sl],
                                 outputs=[diff_html, diff_text_state], show_progress='hidden')
        diff_apply_btn.click(apply_suggestion, inputs=diff_text_state, outputs=[bw_text, bw_recipe_dd],
                             show_progress='hidden')
        recipe_btn.click(load_recipe, inputs=recipe_dd,
                         outputs=[ckpt_a_dd, ckpt_b_dd, ckpt_c_dd, method_dd, alpha_sl, beta_sl, bw_text,
                                  merge_layer_rules_tb, use_alpha_ratio_cb, alpha_ratio_tb, use_beta_ratio_cb,
                                  beta_ratio_tb, dare_seed_num, preserve_norm_cb, vae_dd, recipe_notice],
                         show_progress='hidden')

        # Friendly layer picks simply generate the same transparent rules the
        # engine consumes; users can still inspect or edit them if needed.
        merge_layer_add_btn.click(add_easy_layer_target,
                                  inputs=[merge_layer_rules_tb, merge_layer_target_dd, merge_layer_strength_sl],
                                  outputs=merge_layer_rules_tb, show_progress='hidden')
        lora_layer_add_btn.click(add_easy_layer_target,
                                 inputs=[lora_layer_rules_tb, lora_layer_target_dd, lora_layer_strength_sl],
                                 outputs=lora_layer_rules_tb, show_progress='hidden')

        # -- ↻ refresh buttons
        def _refresh_all():
            ckpts, loras, vaes, gen_ckpts, meta_ckpts, quant_archives = refresh_all_dropdowns()
            lo_opts = ['(none)'] + loras
            return (gr.update(choices=ckpts), gr.update(choices=ckpts), gr.update(choices=['(none)'] + ckpts),
                    gr.update(choices=['(none)'] + vaes),
                    gr.update(choices=ckpts), gr.update(choices=lo_opts), gr.update(choices=lo_opts),
                    gr.update(choices=lo_opts), gr.update(choices=lo_opts),
                    *[gr.update(choices=lo_opts) for _ in range(LORA_EXTRA_SLOTS)],
                    gr.update(choices=ckpts), gr.update(choices=vaes),
                    gr.update(choices=meta_ckpts), gr.update(choices=gen_ckpts),
                    gr.update(choices=gen_ckpts), gr.update(choices=quant_archives),
                    library_view(), ui.empty_models_notice(len(ckpts)),
                    gr.update(choices=[n for n in gen_ckpts if n.startswith('[output] ')]),
                    gr.update(choices=gen_ckpts), gr.update(choices=gen_ckpts), gr.update(choices=gen_ckpts),
                    gr.update(choices=[n for n in gen_ckpts if n.startswith('[output] ')]))
        refresh_outputs = [ckpt_a_dd, ckpt_b_dd, ckpt_c_dd, vae_dd, base_ckpt_dd, lora1_dd, lora2_dd, lora3_dd,
                           lora4_dd, *xl_dds, vae_ckpt_dd, vae_vae_dd, meta_dd, gen_ckpt_dd, quant_ckpt_dd,
                           quant_archive_dd, lib_html, merge_notice, recipe_dd, cmp_a_dd, cmp_b_dd, cmp_m_dd, lrecipe_dd]
        for _btn in (merge_refresh_btn, lora_refresh_btn, vae_refresh_btn, gen_refresh_btn, meta_refresh_btn,
                     lib_refresh_btn):
            _btn.click(_refresh_all, outputs=refresh_outputs, show_progress='hidden')
        # Switching tabs (or reloading the page) always shows the current files.
        for _tab in (merge_tab, gen_tab, quant_tab, lib_tab):
            _tab.select(_refresh_all, outputs=refresh_outputs, show_progress='hidden')
        demo.load(_refresh_all, outputs=refresh_outputs, show_progress='hidden')
        demo.load(ui.status_chips_html, outputs=status_html, show_progress='hidden')

        # -- jobs
        merge_evt = merge_btn.click(
            do_merge_ui,
            inputs=[ckpt_a_dd, ckpt_b_dd, ckpt_c_dd, method_dd, alpha_sl, beta_sl, bw_text,
                    pred_a_dd, pred_b_dd, vae_dd, out_name_tb, fp16_cb,
                    use_alpha_ratio_cb, alpha_ratio_tb, use_beta_ratio_cb, beta_ratio_tb, dare_seed_num,
                    scan_inputs_cb, merge_layer_rules_tb, preserve_norm_cb, health_cb],
            outputs=[merge_log, merge_progress, merge_cancel_state, merge_btn, merge_health_md, merge_out_state],
            show_progress='hidden', api_name='do_merge')
        lora_evt = lora_bake_btn.click(
            do_lora_bake_ui,
            inputs=[base_ckpt_dd, lora1_dd, w1_sl, lora2_dd, w2_sl, lora3_dd, w3_sl, lora4_dd, w4_sl,
                    unet_w_sl, te_w_sl, lora_bw_text, final_blend_cb, blend_bw_text, lora_out_name_tb, lora_fp16_cb,
                    lora_layer_rules_tb, lora_resolve_cb, lora_check_cb, *xl_flat],
            outputs=[lora_log, lora_progress, lora_cancel_state, lora_bake_btn, lora_check_view],
            show_progress='hidden')

        # -- LoRA quality tools
        _lq_in = [base_ckpt_dd, lora1_dd, w1_sl, lora2_dd, w2_sl, lora3_dd, w3_sl, lora4_dd, w4_sl,
                  unet_w_sl, te_w_sl, lora_bw_text, *xl_flat]
        lora_add_btn.click(add_lora_row, inputs=xl_count, outputs=[xl_count, lora_add_btn, lora_rm_btn, *xl_rows],
                           show_progress='hidden', queue=False)
        lora_rm_btn.click(remove_lora_row, inputs=xl_count, outputs=[xl_count, lora_add_btn, lora_rm_btn, *xl_rows, *xl_flat],
                          show_progress='hidden', queue=False)
        lora_analyse_btn.click(do_lora_analyze, inputs=_lq_in,
                               outputs=[lora_report_view, lora_rep_state, lora_pred_view, lora_analyse_btn],
                               show_progress='hidden')
        for _c in (w1_sl, w2_sl, w3_sl, w4_sl, *xl_sls, unet_w_sl, te_w_sl, lora_bw_text):    # live prediction
            _c.change(do_lora_predict, inputs=[lora_rep_state, *_lq_in], outputs=lora_pred_view,
                      show_progress='hidden', queue=False)
        lora_suggest_btn.click(do_lora_suggest, inputs=[lora_rep_state, *_lq_in],
                               outputs=[lora_bw_text, lora_bw_recipe_dd, w1_sl, w2_sl, w3_sl, w4_sl, *xl_sls, lora_pred_view,
                                        lora_tools_notice], show_progress='hidden')
        lora_equalise_btn.click(do_lora_equalise, inputs=[lora_rep_state, *_lq_in],
                                outputs=[w1_sl, w2_sl, w3_sl, w4_sl, *xl_sls, lora_pred_view, lora_tools_notice],
                                show_progress='hidden')
        lrecipe_btn.click(load_lora_recipe, inputs=lrecipe_dd,
                          outputs=[base_ckpt_dd, lora1_dd, lora2_dd, lora3_dd, lora4_dd, w1_sl, w2_sl, w3_sl, w4_sl,
                                   unet_w_sl, te_w_sl, lora_bw_text, lora_layer_rules_tb, final_blend_cb,
                                   blend_bw_text, lrecipe_notice], show_progress='hidden')
        lrecipe_btn.click(load_lora_recipe_extra, inputs=lrecipe_dd,
                          outputs=[xl_count, lora_add_btn, lora_rm_btn, *xl_rows, *xl_flat], show_progress='hidden')
        lora_prev_btn.click(
            do_lora_preview,
            inputs=[gen_session_state, base_ckpt_dd, lora1_dd, w1_sl, lora2_dd, w2_sl, lora3_dd, w3_sl, lora4_dd, w4_sl,
                    unet_w_sl, te_w_sl, lora_bw_text, lora_layer_rules_tb, lora_mults_tb,
                    pos_prompt, neg_prompt, steps_sl, cfg_sl, width_num, height_num, seed_num, clip_skip_sl,
                    gen_sched_dd, gen_perf_dd, *xl_flat],
            outputs=[lora_prev_gallery, lora_prev_progress, lora_prev_log, lora_prev_btn, gen_session_state,
                     gen_model_status, gen_btn], show_progress='hidden')
        vae_evt = vae_bake_btn.click(
            do_vae_bake,
            inputs=[vae_ckpt_dd, vae_vae_dd, vae_replace_cb, vae_out_name_tb, vae_fp16_cb],
            outputs=[vae_log, vae_progress, vae_cancel_state, vae_bake_btn], show_progress='hidden')
        for _evt in (merge_evt, lora_evt, vae_evt):   # a finished result shows up everywhere automatically
            _after = _evt.then(_refresh_all, outputs=refresh_outputs, show_progress='hidden'
                               ).then(ui.status_chips_html, outputs=status_html, show_progress='hidden')
            if _evt is merge_evt:                      # then offer the new file for a same-seed comparison
                _after.then(prefill_compare, inputs=[ckpt_a_dd, ckpt_b_dd, merge_out_state],
                            outputs=[cmp_a_dd, cmp_b_dd, cmp_m_dd], show_progress='hidden')

        def _quant_action_change(action):
            restoring = action == QUANT_RESTORE
            return (gr.update(visible=not restoring), gr.update(visible=restoring),
                    gr.update(visible=action in QUANT_MODE_ACTIONS and QUANT_MODE_ACTIONS[action] != 'bf16'),
                    quant_help_html(action))
        quant_action_dd.change(_quant_action_change, inputs=quant_action_dd,
                               outputs=[quant_ckpt_dd, quant_archive_dd, quant_keep_cb, quant_help], show_progress='hidden')
        quant_evt = quant_run_btn.click(
            do_quantize, inputs=[quant_action_dd, quant_ckpt_dd, quant_archive_dd, quant_out_name_tb, quant_keep_cb],
            outputs=[quant_log, quant_progress, quant_cancel_state, quant_run_btn], show_progress='hidden')
        quant_evt.then(_refresh_all, outputs=refresh_outputs, show_progress='hidden'
                       ).then(ui.status_chips_html, outputs=status_html, show_progress='hidden')

        for _stop in (merge_stop_btn, lora_stop_btn, vae_stop_btn, quant_stop_btn, gen_stop_btn, gen_load_stop_btn,
                  cmp_stop_btn, lora_prev_stop_btn):
            _stop.click(stop_job, show_progress='hidden')

        # -- library
        upload_widget.upload(upload_to_input, inputs=[upload_widget, upload_dest_dd],
                             outputs=[lib_html, upload_widget], show_progress='hidden'
                             ).then(_refresh_all, outputs=refresh_outputs, show_progress='hidden')
        def _after_delete(*current):
            """Refresh every file list; clear any selection whose file is gone (so no 'not in choices' error later)."""
            ups = list(_refresh_all())
            for i, cur in enumerate(current):
                up = ups[i] if i < len(ups) else None
                if isinstance(up, dict) and 'choices' in up and isinstance(cur, str):
                    names = {c if isinstance(c, str) else c[0] for c in up['choices']}
                    if cur not in names:
                        up['value'] = None
            return ups
        lib_del_btn.click(
            delete_library_files, inputs=[lib_del_dd, lib_del_confirm], outputs=[lib_html, lib_del_notice, lib_del_dd],
            show_progress='hidden',
            js="(sel, c) => { if (!sel || !sel.length) return [sel, 'yes']; "
               "const list = sel.map(v => '<li><span>' + window.mbDialog.esc(v.split('|').slice(1).join('|')) + '</span><span>' "
               "+ window.mbDialog.esc(({ckpt:'Checkpoint',lora:'LoRA',vae:'VAE',merge:'Merge',quant:'Archive',img:'Image',other:'Other'})[v.split('|')[0]] || '') + '</span></li>').join(''); "
               "return window.mbDialog.confirm({title: 'Delete ' + sel.length + (sel.length === 1 ? ' file?' : ' files?'), danger: true, "
               "ok: 'Delete', cancel: 'Keep them', html: '<p>These files will be permanently deleted from your workspace. "
               "This cannot be undone.</p><ul>' + list + '</ul>'}).then(ok => [sel, ok ? 'yes' : '']); }"
        ).then(_after_delete, inputs=refresh_outputs, outputs=refresh_outputs, show_progress='hidden')
        lib_one_btn.click(
            delete_one_library_file, inputs=lib_one_tb, outputs=[lib_html, lib_del_notice, lib_del_dd],
            show_progress='hidden'
        ).then(_after_delete, inputs=refresh_outputs, outputs=refresh_outputs, show_progress='hidden')
        # -- download hub (its own queue: a long download must not block Stop or the rest of the app)
        for _go in (hub_go_btn.click, hub_link_tb.submit):
            _go(hub_download, inputs=[hub_link_tb, hub_dest_dd, hub_civ_tb, hub_hf_tb], outputs=[hub_prog, hub_notice],
                show_progress='hidden', concurrency_limit=1, concurrency_id='mb-download'
                ).then(_after_delete, inputs=refresh_outputs, outputs=refresh_outputs, show_progress='hidden')
        hub_stop_btn.click(hub_stop, outputs=hub_notice, show_progress='hidden', concurrency_limit=None)
        hub_discard_btn.click(hub_discard, outputs=hub_notice, show_progress='hidden')
        _key_outputs = [hub_keys_html, hub_civ_tb, hub_hf_tb, hub_keys_notice]
        hub_save_btn.click(hub_save_keys, inputs=[hub_civ_tb, hub_hf_tb], outputs=_key_outputs, show_progress='hidden')
        hub_forget_btn.click(hub_forget_keys, outputs=_key_outputs, show_progress='hidden')
        meta_read_btn.click(do_read_metadata, inputs=meta_dd, outputs=meta_md, show_progress='minimal')

        # -- generator
        res_dd.change(lambda choice: RES_PRESETS[choice], inputs=res_dd, outputs=[width_num, height_num],
                      show_progress='hidden')
        arch_dd.change(
            on_arch_change, inputs=arch_dd,
            outputs=[gen_ckpt_dd, arch_notes_md, steps_sl, cfg_sl,
                     res_dd, gen_sched_dd, clip_skip_sl],
            show_progress='hidden')
        _parts = [gen_tf_dd, gen_te_dd, gen_vae_dd]
        for _event in (arch_dd.change, gen_refresh_btn.click, gen_tab.select):
            _event(on_transformer_choices, inputs=[arch_dd] + _parts, outputs=_parts, show_progress='hidden')
        load_evt = gen_load_btn.click(
            do_load_checkpoint,
            inputs=[gen_session_state, gen_ckpt_dd, arch_dd, gen_tf_dd, gen_te_dd, gen_vae_dd,
                    gen_sched_dd, gen_perf_dd],
            outputs=[gen_session_state, gen_log, gen_load_cancel_state, gen_btn, gen_model_status],
            show_progress='hidden')
        generate_evt = gen_btn.click(
            do_generate,
            inputs=[gen_session_state, pos_prompt, neg_prompt, steps_sl, cfg_sl, width_num, height_num,
                    seed_num, n_images_sl, clip_skip_sl, gen_sched_dd],
            outputs=[gen_gallery, gen_log, gen_cancel_state, gen_progress, gen_btn],
            show_progress='hidden')

        compare_evt = cmp_btn.click(
            do_compare,
            inputs=[gen_session_state, cmp_a_dd, cmp_b_dd, cmp_m_dd, pos_prompt, neg_prompt, steps_sl, cfg_sl,
                    width_num, height_num, seed_num, clip_skip_sl, gen_sched_dd, gen_perf_dd],
            outputs=[cmp_gallery, cmp_progress, cmp_log, cmp_btn, gen_session_state, gen_model_status, gen_btn],
            show_progress='hidden')

        gal_outs = [gal_grid, gal_paths, gal_note]
        gal_tab.select(gallery_refresh, outputs=gal_outs, show_progress='hidden')
        gal_refresh_btn.click(gallery_refresh, outputs=gal_outs, show_progress='hidden')
        generate_evt.then(gallery_refresh, outputs=gal_outs, show_progress='hidden')
        gal_grid.select(gallery_select, inputs=gal_paths, outputs=[gal_view, gal_meta, gal_sel], show_progress='hidden')
        gal_use_btn.click(gallery_use_settings, inputs=gal_sel,
                          outputs=[pos_prompt, neg_prompt, steps_sl, cfg_sl, width_num, height_num, seed_num,
                                   clip_skip_sl, gen_subtabs], show_progress='hidden')

        for _evt in (load_evt, generate_evt, compare_evt):   # header chip reflects 'Ready' the moment a job ends
            _evt.then(ui.status_chips_html, outputs=status_html, show_progress='hidden')

        demo.unload(_on_tab_closed)

    return demo


def _purge_old_cache(max_age_s: float = 86400.0) -> int:
    """Remove leftovers in Gradio's cache from earlier runs (older than a day)."""
    import shutil
    removed, now = 0, time.time()
    try:
        for p in _CACHE_DIR.iterdir():
            try:
                if now - p.stat().st_mtime > max_age_s:
                    shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
                    removed += 1
            except OSError:
                pass
    except OSError:
        pass
    return removed


def _parse_auth(text):
    if not text:
        return None
    user, sep, pw = text.partition(':')
    if not sep or not user or not pw:
        raise SystemExit('--auth must look like  username:password')
    return (user, pw)


def main():
    parser = argparse.ArgumentParser(description='Model Breeder — Gradio Edition')
    parser.add_argument('--share', action='store_true', help='Create a public gradio.live share link')
    parser.add_argument('--port', type=int, default=None,
                        help='Server port (default: first free port from 7860 upward)')
    parser.add_argument('--listen', action='store_true',
                        help='Bind to 0.0.0.0 so other devices on your LAN can connect (default: this machine only)')
    parser.add_argument('--server-name', type=str, default=None,
                        help='Bind address (same effect as --listen when 0.0.0.0)')
    parser.add_argument('--auth', type=str, default=os.environ.get('MODEL_BREEDER_AUTH'),
                        help='Require a login, as username:password (also env MODEL_BREEDER_AUTH). '
                             'Strongly recommended with --listen or --share.')
    parser.add_argument('--inbrowser', action='store_true', help='Open the UI in your browser when ready')
    parser.add_argument('--reset-lock', action='store_true',
                        help='Remove the app lock (Settings -> Security) and exit. Use it if you forgot the secret.')
    parser.add_argument('--allow-unsafe-ckpt', action='store_true',
                        help='Allow loading legacy .ckpt pickle files that fail safe loading. '
                             'A malicious .ckpt can run code on your PC — only for files you trust.')
    args = parser.parse_args()

    _setup_logging()
    _moved = paths.migrate_old_layout()          # after an update from 2.4 or older: remove the stale flat copies once
    if _moved:
        logger.info('tidied the folder after the update to the new layout: removed %s', ', '.join(_moved))
    if args.reset_lock or os.environ.get('MODEL_BREEDER_RESET_LOCK', '').strip().lower() in ('1', 'true', 'yes'):
        LOCK.reset()
        print('App lock removed.' + ('' if not args.reset_lock else ' You can start the app normally now.'))
        if args.reset_lock:
            return
    if args.allow_unsafe_ckpt:
        engine.set_allow_unsafe_pickle(True)
        print('WARNING: unsafe .ckpt loading is ENABLED (--allow-unsafe-ckpt).')

    in_colab = _in_colab()
    if args.server_name:
        server_name = args.server_name
    elif args.listen:
        server_name = '0.0.0.0'
    else:
        server_name = None if in_colab else '127.0.0.1'
    exposed = bool(args.share or args.listen or server_name not in (None, '127.0.0.1', 'localhost'))
    auth = _parse_auth(args.auth)
    _QUIT_POLICY.update(exposed=bool(exposed or in_colab), auth=bool(auth))   # Colab always shares a public link
    if in_colab and not auth:
        print('NOTE: Colab publishes a public gradio.live link. Anyone who has the link can use this app and read or write '
              'files in its workspace — add  --auth user:password  to COMMANDLINE_ARGS to require a login.')
    if exposed and not auth and not in_colab:
        print('WARNING: the app is reachable beyond this PC but has no login. Anyone who can reach it can '
              'run jobs and read/write files in the workspace. Add  --auth user:password  to COMMANDLINE_ARGS.')
    if 'onedrive' in str(DATA_DIR).lower():
        print('WARNING: the workspace is inside a OneDrive folder. Syncing multi-GB models is slow and can lock '
              'files mid-write. Set MODEL_BREEDER_DIR (webui-user.bat) to a folder outside OneDrive.')

    with BOOT.step('env', 'Checking the environment'):
        try:
            ver = tuple(int(x) for x in gr.__version__.split('.')[:2])
            if not ((6, 32) <= ver < (6, 40)):
                print(f'NOTE: Gradio {gr.__version__} is outside the tested range (6.32-6.39). It should work, but the '
                      f'styling is only verified there:  pip install "gradio>=6.32,<6.40"')
        except Exception:
            pass
    with BOOT.step('clean', 'Cleaning leftover temp files'):
        _purge_old_cache()
        try:                                   # temporary files of a preview that was killed mid-way
            import shutil
            if PREVIEW_DIR.is_dir():
                for _d in PREVIEW_DIR.iterdir():
                    shutil.rmtree(_d, ignore_errors=True)
        except OSError:
            pass
        removed = guards.purge_stale_partials(OUTPUT_CKPT_DIR, CHECKPOINTS_DIR, LORAS_DIR, VAE_DIR)
        if removed:
            print(f'Cleaned up {removed} leftover temp file(s) from an interrupted earlier run.')

    with BOOT.step('settings', 'Loading settings and security'):
        devicecare.CARE.configure(DATA_DIR)
        guards.JOB_START_HOOKS.append(resources.on_job_start)
        guards.JOB_START_HOOKS.append(memtrim.on_job_start)
        guards.JOB_END_HOOKS.append(memtrim.on_job_end)
        memtrim.start_watcher(_unload_idle_models, lambda: guards.JOB_LOCK.busy)
        resources.apply(settings.load(DATA_DIR)['res_mode'])
        updater.configure(paths.APP_ROOT, busy=lambda: guards.JOB_LOCK.busy, exit_fn=_terminate_process, in_colab=in_colab)
        updater.UPDATER.lock_fn = lambda: LOCK.enabled
    # Set by the previous process when it restarted us after an update (popped so it is not inherited again).
    just_updated = os.environ.pop('MB_UPDATED', '')
    open_new_tab = os.environ.pop('MB_UPDATE_TAB', '') == '1'
    if just_updated:
        args.inbrowser = False                 # the old tab hands over (or reloads itself): never two extra tabs
    with BOOT.step('ui', 'Building the interface'):
        demo = build_app()
    warmup.start_thread(log=logger.info)     # background: import diffusers etc. while the splash is showing
    if just_updated and open_new_tab:
        threading.Thread(target=updater.open_after_update, args=(lambda: getattr(demo, 'local_url', None), dialogs.APP_VERSION),
                         daemon=True, name='mb-open-after-update').start()
    demo.queue(default_concurrency_limit=4).launch(
        head=settings.head_html() + security.head_html() + dialogs.head_html(str(DATA_DIR)) + library_js.head_html() + sound_js.head_html() + relpage.head_html(dialogs.APP_VERSION) + updater.head_html() + i18n.head_html() + dna.head_html() + splash.head_html(),
        app_kwargs={'middleware': [Middleware(security.LockGate, lock=LOCK), Middleware(boot.BootRoute), Middleware(updates.UpdateRoute),
                                Middleware(updater.UpdaterRoutes, updater=updater.UPDATER, allowed=quit_allowed)]},
        share=args.share or in_colab,
        server_name=server_name,
        server_port=args.port,          # None -> Gradio picks the first free port from 7860
        auth=auth,
        inbrowser=args.inbrowser,
        show_error=True,
        debug=in_colab,
    )


if __name__ == '__main__':
    main()
