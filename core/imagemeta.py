"""Image metadata for Model Breeder (v2.3).

Every generated PNG carries two text chunks:

* ``parameters`` — the de-facto "Automatic1111" text block (prompt, ``Negative prompt:`` and a settings line),
  so other tools (A1111, Forge, ComfyUI importers, CivitAI) can read the picture's recipe.
* ``model_breeder`` — the same data as JSON, plus a few extras (architecture, scheduler, speed mode, time).

Reading is tolerant: a picture without metadata, or with a hand-edited chunk, never raises. Everything that
is later shown in the UI is HTML-escaped by the caller (``info_html``), because the text is untrusted
(an image may have come from anywhere).
"""
from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path
from typing import Optional

APP_NAME = 'Model Breeder'
JSON_KEY = 'model_breeder'
A1111_KEY = 'parameters'
MAX_TEXT = 20000          # never embed / parse more than this many characters of any one field

_SETTING_RE = re.compile(r'\s*([A-Za-z][A-Za-z0-9 _/.\-]*?):\s*("(?:[^"\\]|\\.)*"|[^,]*)(?:,|$)')


def _clip(value, n: int = MAX_TEXT) -> str:
    return str(value if value is not None else '')[:n]


def safe_model_name(name) -> str:
    """Never write a local folder path (it would carry the user's account name) into a picture that may be shared:
    keep only the last part. Hugging Face ids such as 'org/model' are left as they are."""
    name = _clip(name, 300).strip()
    if re.match(r'^([A-Za-z]:[\\/]|[\\/]|~)', name) or '\\' in name:
        return re.split(r'[\\/]+', name.rstrip('\\/'))[-1]
    return name


def build(prompt, negative, *, steps, cfg, seed, width, height, sampler='', model='', clip_skip=1,
          arch='', perf='', version='', image_index=None, batch=None) -> dict:
    """The metadata record (a plain dict) for one image."""
    return {
        'prompt': _clip(prompt), 'negative': _clip(negative),
        'steps': int(steps), 'cfg': float(cfg), 'seed': int(seed),
        'width': int(width), 'height': int(height),
        'sampler': _clip(sampler, 200), 'model': safe_model_name(model), 'clip_skip': int(clip_skip or 1),
        'arch': _clip(arch, 100), 'perf': _clip(perf, 100),
        'app': f'{APP_NAME} {version}'.strip(), 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'image_index': image_index, 'batch': batch,
    }


def to_a1111(meta: dict) -> str:
    """Render ``meta`` as the A1111 'parameters' text block."""
    parts = [f"Steps: {meta.get('steps')}"]
    if meta.get('sampler'):
        parts.append(f"Sampler: {meta['sampler']}")
    parts.append(f"CFG scale: {meta.get('cfg'):g}" if isinstance(meta.get('cfg'), (int, float)) else 'CFG scale: ?')
    parts.append(f"Seed: {meta.get('seed')}")
    parts.append(f"Size: {meta.get('width')}x{meta.get('height')}")
    if meta.get('model'):
        parts.append(f"Model: {meta['model']}")
    if (meta.get('clip_skip') or 1) > 1:
        parts.append(f"Clip skip: {meta['clip_skip']}")
    parts.append(f"Version: {meta.get('app', APP_NAME)}")
    text = (meta.get('prompt') or '').strip()
    neg = (meta.get('negative') or '').strip()
    if neg:
        text += f'\nNegative prompt: {neg}'
    return f'{text}\n{", ".join(parts)}'


def pnginfo(meta: dict):
    """A PIL ``PngInfo`` carrying both chunks (imports PIL lazily)."""
    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    info.add_text(A1111_KEY, to_a1111(meta))
    info.add_text(JSON_KEY, json.dumps(meta, ensure_ascii=False))
    return info


def parse_a1111(text: str) -> dict:
    """Parse an A1111 'parameters' block (also from other tools) into the same shape as ``build``."""
    text = _clip(text)
    lines = text.splitlines()
    out = {'prompt': '', 'negative': ''}
    if not lines:
        return out
    settings_line = ''
    if re.match(r'^\s*Steps:\s*\d', lines[-1]):
        settings_line = lines[-1]
        lines = lines[:-1]
    body = '\n'.join(lines)
    if 'Negative prompt:' in body:
        pos, neg = body.split('Negative prompt:', 1)
        out['prompt'], out['negative'] = pos.strip(), neg.strip()
    else:
        out['prompt'] = body.strip()
    for key, val in _SETTING_RE.findall(settings_line):
        val = val.strip().strip('"')
        k = key.strip().lower()
        try:
            if k == 'steps':
                out['steps'] = int(float(val))
            elif k == 'cfg scale':
                out['cfg'] = float(val)
            elif k == 'seed':
                out['seed'] = int(float(val))
            elif k == 'size' and 'x' in val:
                w, h = val.lower().split('x', 1)
                out['width'], out['height'] = int(w), int(h)
            elif k == 'sampler':
                out['sampler'] = val
            elif k == 'model':
                out['model'] = val
            elif k == 'clip skip':
                out['clip_skip'] = int(float(val))
            elif k == 'version':
                out['app'] = val
        except (ValueError, TypeError):
            continue
    return out


def read(path) -> Optional[dict]:
    """The metadata stored in an image file, or None when there is none (or the file is unreadable)."""
    try:
        from PIL import Image
        with Image.open(str(path)) as im:
            text = dict(getattr(im, 'text', None) or im.info or {})
            size = im.size
    except Exception:
        return None
    meta = None
    raw = text.get(JSON_KEY)
    if isinstance(raw, str):
        try:
            data = json.loads(raw[:200000])
            if isinstance(data, dict):
                meta = data
        except (ValueError, TypeError):
            meta = None
    if meta is None and isinstance(text.get(A1111_KEY), str):
        meta = parse_a1111(text[A1111_KEY])
        meta['source'] = 'parameters'
    if meta is None:
        return None
    meta.setdefault('width', size[0])
    meta.setdefault('height', size[1])
    return meta


# ─────────────────────────────────────────────────────────────────────────
# Presentation (always escaped)
# ─────────────────────────────────────────────────────────────────────────
def _e(v) -> str:
    return html.escape(str(v), quote=True)


def info_html(meta: Optional[dict], filename: str = '') -> str:
    """The metadata panel shown under a Gallery image."""
    head = f'<div class="mb-meta-file">{_e(filename)}</div>' if filename else ''
    if not meta:
        return (f'<div class="mb-meta">{head}<div class="mb-meta-none">This picture has no Model Breeder or '
                f'Automatic1111 metadata. (Pictures made with older versions, or edited in another program, '
                f'do not carry it.)</div></div>')

    def block(title, text, cls=''):
        if not text:
            return ''
        return (f'<div class="mb-meta-blk {cls}"><div class="mb-meta-h">{_e(title)}</div>'
                f'<div class="mb-meta-t">{_e(text)}</div></div>')
    rows = []
    for label, key, fmt in (('Model', 'model', None), ('Architecture', 'arch', None), ('Sampler', 'sampler', None),
                            ('Steps', 'steps', None), ('CFG scale', 'cfg', lambda v: f'{v:g}'), ('Seed', 'seed', None),
                            ('Size', None, None), ('Clip skip', 'clip_skip', None), ('Speed mode', 'perf', None),
                            ('Created', 'created', None), ('App', 'app', None)):
        if key is None:
            if meta.get('width') and meta.get('height'):
                val = f"{meta['width']} × {meta['height']}"
            else:
                continue
        else:
            val = meta.get(key)
            if val in (None, ''):
                continue
            if fmt:
                try:
                    val = fmt(val)
                except (ValueError, TypeError):
                    pass
        rows.append(f'<div class="mb-meta-k">{_e(label)}</div><div class="mb-meta-v">{_e(val)}</div>')
    grid = f'<div class="mb-meta-grid">{"".join(rows)}</div>' if rows else ''
    return (f'<div class="mb-meta">{head}{block("Prompt", meta.get("prompt"))}'
            f'{block("Negative prompt", meta.get("negative"), "neg")}{grid}</div>')


def settings_from(meta: dict) -> Optional[dict]:
    """Values for 'Use these settings' (only keys that are present and sane)."""
    if not meta:
        return None
    out = {}
    for k in ('prompt', 'negative'):
        if isinstance(meta.get(k), str):
            out[k] = meta[k]
    for k, lo, hi, cast in (('steps', 1, 150, int), ('cfg', 0, 30, float), ('seed', -1, 2**32 - 1, int),
                            ('width', 64, 4096, int), ('height', 64, 4096, int), ('clip_skip', 1, 12, int)):
        try:
            v = cast(meta[k])
        except (KeyError, ValueError, TypeError):
            continue
        out[k] = max(lo, min(hi, v))
    return out


# ─────────────────────────────────────────────────────────────────────────
# Gallery helpers: listing and small cached thumbnails
# ─────────────────────────────────────────────────────────────────────────
IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.webp')
THUMB_PX = 360


def list_images(folder, limit: int = 200) -> list:
    """Image files in ``folder`` (not recursive), newest first, at most ``limit``."""
    try:
        files = [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    except OSError:
        return []

    def _mtime(p):
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0
    files.sort(key=_mtime, reverse=True)
    return files[:max(1, int(limit))]


def thumbnail(path, cache_dir) -> Optional[Path]:
    """A small JPEG of ``path`` kept in ``cache_dir`` (re-made when the picture changes). The Gallery shows
    these, so Gradio copies a few KB per picture instead of the full-size PNG. None if unreadable."""
    import hashlib
    try:
        path = Path(path)
        st = path.stat()
        key = hashlib.sha1(f'{path.resolve()}|{st.st_mtime_ns}|{st.st_size}'.encode('utf-8', 'replace')).hexdigest()[:20]
        out = Path(cache_dir) / f'{key}.jpg'
        if out.exists():
            return out
        from PIL import Image
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        with Image.open(str(path)) as im:
            im.draft('RGB', (THUMB_PX * 2, THUMB_PX * 2))
            im = im.convert('RGB')
            im.thumbnail((THUMB_PX, THUMB_PX))
            tmp = out.with_suffix('.tmp')
            im.save(str(tmp), 'JPEG', quality=82)
        tmp.replace(out)
        return out
    except Exception:
        return None


def prune_thumbs(cache_dir, keep: int = 600) -> None:
    """Keep the thumbnail cache bounded (oldest files removed first)."""
    try:
        files = sorted(Path(cache_dir).glob('*.jpg'), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[keep:]:
            p.unlink(missing_ok=True)
    except OSError:
        pass
