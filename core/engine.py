"""
Model Breeder — Gradio Edition — Engine
========================================
Pure-python engine for streaming Stable Diffusion checkpoint merging, LoRA
baking, VAE baking, metadata inspection, and image generation. Ported from
the original "Model Breeder" Jupyter/Colab notebook, with all ipywidgets /
IPython.display UI code removed and replaced with plain callback hooks
(progress_cb(percent), log_cb(message)) so it can be driven from Gradio,
a CLI, or anything else.

Design choices carried over from the source notebook (and why):
  - Everything is streamed tensor-by-tensor straight to disk. Nothing ever
    holds two full checkpoints in RAM at once — this is what makes 6-7GB
    SDXL merges possible on a free Colab / laptop.
  - Every merged tensor is NaN/Inf-sanitised and clamped to the FP16-safe
    range before being written, and the whole output file is re-scanned
    after writing (post-flight) — if anything corrupt slipped through, the
    file is deleted rather than left on disk looking fine.
  - Legacy .ckpt files are pickles. torch.load(weights_only=True) is always
    tried first; only on failure does this fall back to the unsafe pickle
    path, with a loud, visible warning surfaced through log_cb — never
    silently.
"""
from __future__ import annotations

import gc
import fnmatch
import html
import json
import math
import os
import queue
import re
import struct
import threading
import time
import weakref
import zlib
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import torch
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file

import devicecare
import memtrim
import dit
import local_parts
import guards
import resources

# ─────────────────────────────────────────────────────────────────────────
# Streaming-write durability helper (CRITIQUE.md D1): wraps a file handle
# and fsyncs to physical disk every ~200MB written, so the on-screen
# progress percentage tracks bytes actually durable, not just buffered.
# ─────────────────────────────────────────────────────────────────────────
class _DurableWriter:
    """Wraps a file handle for the streaming writers. fsyncs every `sync_every_bytes` (default: the resource mode's
    flush cadence, 200 MB when Balanced) so the progress shown tracks bytes that are really on disk; counts the bytes
    for Device Care's write log; and, only when the user turned write pacing on, writes in 8 MB slices at the chosen
    speed. With pacing off the data goes to the file in a single call, exactly as before."""
    __slots__ = ('f', '_since_sync', '_sync_every')

    def __init__(self, f, sync_every_bytes: int = None):
        self.f = f
        self._since_sync = 0
        self._sync_every = int(sync_every_bytes) if sync_every_bytes else resources.sync_bytes()

    def write(self, data: bytes):
        care = devicecare.CARE
        n = len(data)
        if care.paced() and n > devicecare.SLICE_BYTES // 4:
            mv = memoryview(data).cast('B')
            for off in range(0, len(mv), devicecare.SLICE_BYTES):
                part = mv[off:off + devicecare.SLICE_BYTES]
                care.throttle(len(part))
                self.f.write(part)
        else:
            if care.paced():
                care.throttle(n)
            self.f.write(data)
        care.record_write(n)
        self._since_sync += n
        if self._since_sync >= self._sync_every:
            self.f.flush()
            os.fsync(self.f.fileno())
            self._since_sync = 0
            memtrim.maybe_trim()                 # Low-RAM mode: give memory back at every flush (no-op when off)

    def final_sync(self):
        try:
            self.f.flush()
            os.fsync(self.f.fileno())
        except Exception:
            pass
        try:
            devicecare.CARE.finish_job()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────
DTYPE_BYTES = {'F16': 2, 'BF16': 2, 'F32': 4, 'F64': 8, 'I8': 1, 'U8': 1, 'BOOL': 1,
               'I16': 2, 'U16': 2, 'I32': 4, 'U32': 4, 'I64': 8, 'U64': 8,
               'F8_E4M3': 1, 'F8_E5M2': 1}
NONFLOAT_DTYPES = {'I64', 'I32', 'I16', 'I8', 'U8', 'U16', 'U32', 'U64', 'BOOL'}


def _nbytes(dtype: str, shape) -> int:
    """Exact byte size of a tensor entry in a safetensors header. An unknown
    dtype is an error, never a silent guess: a wrong size here would write a
    header whose offsets don't match the data, i.e. a corrupt file."""
    try:
        per = DTYPE_BYTES[dtype]
    except KeyError:
        raise ValueError(f'Unsupported tensor dtype in checkpoint: {dtype!r}') from None
    return per * math.prod(shape)   # math.prod([]) == 1 (scalar); a zero-size dim gives 0


def _close_handle(h) -> None:
    """Release a safetensors handle (and its memory mapping — on Windows a
    mapped file cannot be deleted or overwritten until this happens)."""
    try:
        ex = getattr(h, '__exit__', None)
        if ex is not None:
            ex(None, None, None)
    except Exception:
        pass
TORCH2ST = {torch.int64: 'I64', torch.int32: 'I32', torch.int16: 'I16',
            torch.int8: 'I8', torch.uint8: 'U8', torch.bool: 'BOOL'}

DIT_BLOCK_NAMES = ['IN'] + [f'B{i:02d}' for i in range(1, 19)] + ['OUT']


def names_for(report) -> list:
    """The 20 slot names that fit a LoRA report: IN/B01…B18/OUT for the DiT models, BASE/IN00…OUT08 for SD1.5/SDXL."""
    return list(DIT_BLOCK_NAMES) if (report or {}).get('model') else list(BLOCK_NAMES)


def _slot_ctx(keys):
    """(slot function, 20 slot names) for a key list: the DiT layout for Krea 2 / Z-Image / Anima, the SD one otherwise."""
    info = dit.detect(list(keys))
    if info is None:
        return blk_idx, BLOCK_NAMES
    return dit.Layout(list(keys)).slot, DIT_BLOCK_NAMES


BLOCK_NAMES = ['BASE', 'IN00', 'IN01', 'IN02', 'IN03', 'IN04', 'IN05', 'IN06', 'IN07', 'IN08',
               'MID00', 'OUT00', 'OUT01', 'OUT02', 'OUT03', 'OUT04', 'OUT05', 'OUT06', 'OUT07', 'OUT08']

VAE_PFX = 'first_stage_model.'
VAE_MAP = [('encoder.', VAE_PFX + 'encoder.'), ('decoder.', VAE_PFX + 'decoder.'),
           ('quant_conv.', VAE_PFX + 'quant_conv.'), ('post_quant_conv.', VAE_PFX + 'post_quant_conv.')]

# Generic, content-neutral block-weight presets. 0.0 = keep 100% of Model A
# at that block; 1.0 = full alpha; values >1 extrapolate past B.
# Layout of the 20 values: BASE (text encoder), IN00-IN08, MID, OUT00-OUT08.
_RAMP9 = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
_RISE19 = [round(0.1 + 0.05 * i, 2) for i in range(19)]      # 0.10 ... 1.00 across IN00 -> OUT08


def _bw_vec(te, inp, mid, out) -> str:
    """Build a 20-value block-weight string. `inp`/`out` may be one number or nine numbers."""
    inp = [inp] * 9 if isinstance(inp, (int, float)) else list(inp)
    out = [out] * 9 if isinstance(out, (int, float)) else list(out)
    assert len(inp) == 9 and len(out) == 9
    return ','.join(f'{v:g}' for v in [te, *inp, mid, *out])


_CUSTOM = 'Custom (edit manually below)'

CKPT_RECIPES = {
    'All Blocks Equal (standard full blend)': _bw_vec(1, 1, 1, 1),
    'UNet Only (keep A text encoder)': _bw_vec(0, 1, 1, 1),
    'Text Encoder Only': _bw_vec(1, 0, 0, 0),
    'Style Preserve (A keeps output blocks 4-8)': _bw_vec(1, 1, 1, [1, 1, 1, 1, 0, 0, 0, 0, 0]),
    'Conservative (half strength everywhere)': _bw_vec(0.5, 0.5, 0.5, 0.5),
    'Light Touch (25% of B everywhere)': _bw_vec(0.25, 0.25, 0.25, 0.25),
    'Strong (75% of B everywhere)': _bw_vec(0.75, 0.75, 0.75, 0.75),
    'Details from B (output blocks only, keep A text + structure)': _bw_vec(0, 0, 0, 1),
    'Structure from B (input + middle only, keep A output blocks)': _bw_vec(0, 1, 1, 0),
    'Early Layers Only (IN00-IN08)': _bw_vec(0, 1, 0, 0),
    'Deep Layers Only (IN06-OUT02, composition core)': _bw_vec(0, [0] * 6 + [1] * 3, 1, [1, 1, 1] + [0] * 6),
    'Gradient A to B (more B toward the output)': _bw_vec(0, _RISE19[:9], _RISE19[9], _RISE19[10:]),
    'Gradient B to A (more A toward the output)': _bw_vec(0, _RISE19[::-1][:9], _RISE19[::-1][9], _RISE19[::-1][10:]),
    'Bell Curve (strongest in the middle)': _bw_vec(0, _RAMP9, 1, _RAMP9[::-1]),
    'Inverse Bell (strongest at both ends)': _bw_vec(1, _RAMP9[::-1], 0.2, _RAMP9),
    'Text Encoder Half, UNet Full': _bw_vec(0.5, 1, 1, 1),
    # ── Illustrious / anatomy recipes (supplied by the user; values copied verbatim) ──
    'Anatomy Focus (IN03-IN08 + MID + OUT00-OUT03)': '0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0',
    'Face & Skin (OUT00-OUT04)': '0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,0,0,0,0',
    'Ultimate Detail & Anatomy (Wide-Shot + Close-Up Stability · Max Prompt Adherence)':
        '0.65,0.55,0.48,0.55,0.55,0.65,0.68,0.62,0.60,0.42,0.65,0.68,0.68,0.72,0.72,0.72,0.76,0.82,0.86,0.88',
    'Illustrious Anime x Realism — Tall Anatomy (180-190cm Female · Prompt Adherence Kept)':
        '0.10,0.55,0.25,0.45,0.55,0.62,0.68,0.74,0.70,0.30,0.65,0.55,0.55,0.55,0.60,0.45,0.38,0.28,0.31,0.35',
    'Illustrious Anime/Realism x Mature — Tall Anatomy (180-190cm Mature Female Only)':
        '0.10,0.55,0.25,0.45,0.55,0.62,0.68,0.74,0.70,0.30,0.65,0.58,0.62,0.60,0.60,0.45,0.38,0.28,0.31,0.35',
    'Illustrious Anime x Realism/Mature — Statuesque 190cm (Deformity-Resistant Anatomy)':
        '0.08,0.62,0.28,0.50,0.60,0.68,0.74,0.80,0.76,0.32,0.70,0.65,0.63,0.62,0.65,0.48,0.42,0.32,0.36,0.40',
    'Illustrious Anime x Anime/Mature — Statuesque 190cm (Flat Color · Anime Screencap Style)':
        '0.08,0.62,0.28,0.50,0.60,0.68,0.74,0.80,0.76,0.32,0.70,0.65,0.63,0.62,0.42,0.28,0.15,0.08,0.06,0.06',
    'Illustrious Anime x Realism — Ultimate Anatomy & Material (Prompt Adherence Kept)':
        '0.08,0.68,0.36,0.55,0.58,0.65,0.68,0.62,0.62,0.36,0.68,0.62,0.64,0.66,0.70,0.65,0.70,0.76,0.80,0.84',
    'Illustrious Anime x Realism — Photoreal Portrait (Matte Skin · Tall Slim Mature · Stable Anatomy)':
        '0.08,0.65,0.34,0.45,0.55,0.62,0.68,0.74,0.72,0.34,0.70,0.64,0.66,0.65,0.66,0.52,0.56,0.62,0.66,0.70',
    _CUSTOM: _bw_vec(1, 1, 1, 1),
}
# Short "what is this for" notes shown under the preset dropdown (checkpoint merges only).
CKPT_RECIPE_DESCS = {
    'All Blocks Equal (standard full blend)': 'Every block uses the full alpha. Use it as a baseline to compare targeted recipes against.',
    'UNet Only (keep A text encoder)': 'Merges only the UNet blocks (IN00-IN08, MID, OUT00-OUT08) and keeps A\'s text encoder. Good for style/anatomy transfer without changing prompt behaviour.',
    'Text Encoder Only': 'Transfers only the text encoder (BASE block): B\'s prompt understanding with A\'s UNet image generation.',
    'Style Preserve (A keeps output blocks 4-8)': 'OUT04-OUT08 (style, colour, line) stay A\'s, structure and content blocks come from B. Use it for B\'s anatomy with A\'s art style.',
    'Conservative (half strength everywhere)': 'Halves the effective alpha on every block. Handy with a higher slider alpha (alpha 1.0 → effective 0.5). A safe starting point.',
    'Light Touch (25% of B everywhere)': 'Mixes in only a quarter of B on every block. A gentle nudge toward B.',
    'Strong (75% of B everywhere)': 'Three quarters of B on every block. A strong shift while A still shows through.',
    'Details from B (output blocks only, keep A text + structure)': 'Only the output blocks come from B: fine detail and rendering change, A\'s prompt behaviour and composition stay.',
    'Structure from B (input + middle only, keep A output blocks)': 'Input and middle blocks come from B (layout, pose, structure); A\'s output blocks keep its look.',
    'Early Layers Only (IN00-IN08)': 'Only the input blocks are blended. Mostly affects how the prompt is read into structure.',
    'Deep Layers Only (IN06-OUT02, composition core)': 'Blends the deepest blocks (IN06-IN08, MID, OUT00-OUT02), the composition core, and leaves the rest as A.',
    'Gradient A to B (more B toward the output)': 'B\'s share rises smoothly from the input blocks to the output blocks.',
    'Gradient B to A (more A toward the output)': 'B\'s share falls smoothly from the input blocks to the output blocks.',
    'Bell Curve (strongest in the middle)': 'B\'s share peaks at the middle block and fades toward both ends.',
    'Inverse Bell (strongest at both ends)': 'B\'s share is highest at the first input and last output blocks and lowest in the middle.',
    'Text Encoder Half, UNet Full': 'Half of B\'s text encoder, full UNet blend.',
    'Anatomy Focus (IN03-IN08 + MID + OUT00-OUT03)': 'Targets body-structure, anatomy-detail and torso/face reconstruction blocks while keeping A\'s style output blocks. Aimed at body-shape transfer.',
    'Face & Skin (OUT00-OUT04)': 'Focuses the transfer on the torso, face-shape, eye and skin-colour blocks only. Composition, background and style stay A\'s.',
    'Ultimate Detail & Anatomy (Wide-Shot + Close-Up Stability · Max Prompt Adherence)': 'Tuned for anatomy stability in both wide full-body and close-up shots with strong prompt binding: BASE 0.65, IN07 (the main SDXL pose-structure lever) 0.60, MID00 0.65, output blocks nudged up for crisper detail. Recommended alpha about 0.45-0.65.',
    'Illustrious Anime x Realism — Tall Anatomy (180-190cm Female · Prompt Adherence Kept)': 'For merging Illustrious Anime (A) with Illustrious Realism (B). BASE stays very low (0.10) so prompt adherence stays with the Anime checkpoint; IN02-IN06 ramp upward (0.45 to 0.74) for tall-figure anatomy.',
    'Illustrious Anime/Realism x Mature — Tall Anatomy (180-190cm Mature Female Only)': 'Same base recipe as the Anime x Realism Tall Anatomy preset, for blending an Anime or Realism output with an Illustrious Mature checkpoint for character maturity. Only OUT00-OUT02 differ.',
    'Illustrious Anime x Realism/Mature — Statuesque 190cm (Deformity-Resistant Anatomy)': 'The tallest, most detail-forward of the Illustrious recipes: targets a 190cm mature female silhouette with a clear height difference against male characters.',
    'Illustrious Anime x Anime/Mature — Statuesque 190cm (Flat Color · Anime Screencap Style)': 'Same anatomy, height and maturity settings as the Statuesque 190cm recipe, but the later output blocks are pulled down (OUT03-OUT08 → 0.42 … 0.06) for a flat-colour, anime-screencap look.',
    'Illustrious Anime x Realism — Ultimate Anatomy & Material (Prompt Adherence Kept)': 'For merging an Illustrious Anime checkpoint with an Illustrious Realism checkpoint without changing height or age proportions: skin texture and material rendering, with prompt adherence kept.',
    'Illustrious Anime x Realism — Photoreal Portrait (Matte Skin · Tall Slim Mature · Stable Anatomy)': 'A full photoreal-portrait recipe covering texture, anatomy stability, lighting and body proportion, for blending Illustrious Anime with a Realism checkpoint while keeping prompt adherence.',
}
LORA_RECIPES = {
    'All Blocks Equal (standard bake)': _bw_vec(1, 1, 1, 1),
    'UNet Only (skip text encoder)': _bw_vec(0, 1, 1, 1),
    'Text Encoder Only': _bw_vec(1, 0, 0, 0),
    'Style Overlay (OUT04-OUT08 only)': _bw_vec(0, 0, 0, [0, 0, 0, 0, 1, 1, 1, 1, 1]),
    'Conservative (half strength everywhere)': _bw_vec(0.5, 0.5, 0.5, 0.5),
    'Light Touch (25% everywhere)': _bw_vec(0.25, 0.25, 0.25, 0.25),
    'Strong (75% everywhere)': _bw_vec(0.75, 0.75, 0.75, 0.75),
    'Output Blocks Only (fine detail, OUT00-OUT08)': _bw_vec(0, 0, 0, 1),
    'Input + Middle Only (structure, skip output blocks)': _bw_vec(0, 1, 1, 0),
    'Skip Early Input Blocks (IN00-IN03)': _bw_vec(1, [0] * 4 + [1] * 5, 1, 1),
    'Deep Layers Only (IN06-OUT02)': _bw_vec(0, [0] * 6 + [1] * 3, 1, [1, 1, 1] + [0] * 6),
    'Gradient Low to High (stronger toward the output)': _bw_vec(0, _RISE19[:9], _RISE19[9], _RISE19[10:]),
    'Bell Curve (strongest in the middle)': _bw_vec(0, _RAMP9, 1, _RAMP9[::-1]),
    'Text Encoder Half, UNet Full': _bw_vec(0.5, 1, 1, 1),
    _CUSTOM: _bw_vec(1, 1, 1, 1),
}

METHOD_OPTS = [
    ('Weighted Sum  (A*(1-a) + B*a)', 0),
    ('Add Difference  (A + (B-C)*a)', 1),
    ('Sigmoid Blend  (smooth S-curve)', 2),
    ('SLERP  (spherical interpolation)', 3),
    ('Sum Twice  (A,B via alpha -> C via beta)', 4),
    ('Triple Sum  (A:B:C = 1-(a+b) : a : b)', 5),
    ('DARE Merge  (drop-and-rescale, cross-base-model)', 6),
    ('XDARE  (DARE + CLIP-aware masking)', 7),
    ('TIES  (trim + sign election, A = base)', 8),
]
METHOD_LABEL_TO_MODE = {lbl: m for lbl, m in METHOD_OPTS}
MODE_NAMES = {0: 'Weighted Sum', 1: 'Add Difference', 2: 'Sigmoid Blend', 3: 'SLERP',
              4: 'Sum Twice', 5: 'Triple Sum', 6: 'DARE Merge', 7: 'XDARE', 8: 'TIES'}
# modes whose strength comes from per-block ratio vectors (not the 20 block weights)
RATIO_MODES = (4, 5, 6, 7, 8)
PRESERVE_NORM_MODES = (0, 2, 4, 5)        # the interpolating blends (SLERP already keeps magnitude)
# modes where β is a drop/trim FRACTION rather than a blend strength (never scaled by a layer rule)
DROP_MODES = (6, 7, 8)


# ─────────────────────────────────────────────────────────────────────────
# Small shared helpers
# ─────────────────────────────────────────────────────────────────────────
def is_text_key(k: str) -> bool:
    return ('conditioner' in k or 'cond_stage_model' in k
            or 'text_encoder' in k or 'text_model' in k)


def blk_idx(k: str) -> int:
    """Map an SDXL/SD1.5 checkpoint key to block index 0-19. -1 = unknown."""
    if is_text_key(k):
        return 0
    for i in range(9):
        if f'input_blocks.{i}.' in k or f'input_blocks_{i}_' in k:
            return i + 1
    if 'middle_block' in k:
        return 10
    for i in range(9):
        if f'output_blocks.{i}.' in k or f'output_blocks_{i}_' in k:
            return 11 + i
    return -1


def block_cat(k: str):
    if k.startswith('first_stage_model.'):
        return 'vae', 0
    if is_text_key(k):
        return 'text', 0
    try:
        if 'model.diffusion_model.input_blocks.' in k:
            idx = int(k.split('model.diffusion_model.input_blocks.')[1].split('.')[0])
            return 'input', idx
        if 'model.diffusion_model.middle_block' in k:
            return 'mid', 0
        if 'model.diffusion_model.output_blocks.' in k:
            idx = int(k.split('model.diffusion_model.output_blocks.')[1].split('.')[0])
            return 'output', idx
    except (IndexError, ValueError):
        pass
    return 'other', 0


def _all_finite(vals) -> bool:
    return all(math.isfinite(v) for v in vals)


def parse_bw(s: str):
    try:
        vals = [float(x.strip()) for x in s.strip().split(',')]
    except Exception as e:
        return None, str(e)
    if len(vals) != 20:
        return None, f'Need exactly 20 comma-separated values, got {len(vals)}'
    if not _all_finite(vals):
        # float() happily accepts 'nan' / 'inf'; a NaN weight silently zeroes the layers it touches
        return None, 'Block weights must be ordinary numbers (nan / inf are not allowed)'
    return vals, None


def parse_ratio(s: str):
    """Accepts either a single scalar (uniform across all 20 blocks) or 20
    comma-separated values."""
    s = s.strip()
    try:
        if ',' not in s:
            v = float(s)
            vals = [v] * 20
        else:
            vals = [float(x.strip()) for x in s.split(',')]
            if len(vals) != 20:
                return None, f'Need 20 values, got {len(vals)}'
    except Exception as e:
        return None, str(e)
    if not _all_finite(vals):
        return None, 'Ratios must be ordinary numbers (nan / inf are not allowed)'
    return vals, None


MAX_LAYER_RULES = 500          # generous; stops a pasted megabyte from bloating the file header
MAX_LAYER_PATTERN_LEN = 300


def parse_layer_rules(text: str):
    """Parse ordered ``glob = multiplier`` rules for individual tensor layers.
    Later matching rules win, letting a narrow rule override a broad one.
    A ``#`` starts a comment (whole line or after the rule); no tensor name contains one."""
    rules = []
    for no, raw in enumerate((text or '').splitlines(), 1):
        raw = raw.split('#', 1)[0].strip()
        if not raw:
            continue
        if '=' not in raw:
            return None, f'Line {no}: use  pattern = multiplier'
        pattern, value = (x.strip() for x in raw.split('=', 1))
        if not pattern:
            return None, f'Line {no}: pattern is empty'
        if len(pattern) > MAX_LAYER_PATTERN_LEN:
            return None, f'Line {no}: pattern is longer than {MAX_LAYER_PATTERN_LEN} characters'
        try:
            multiplier = float(value)
        except ValueError:
            return None, f'Line {no}: multiplier is not a number'
        if not math.isfinite(multiplier) or not -3.0 <= multiplier <= 3.0:
            return None, f'Line {no}: multiplier must be finite and between -3 and 3'
        rules.append((pattern, multiplier))
        if len(rules) > MAX_LAYER_RULES:
            return None, f'Too many layer rules (the limit is {MAX_LAYER_RULES})'
    return rules, None


def layer_multiplier(key: str, rules) -> Optional[float]:
    hit = None
    for pattern, multiplier in rules or ():
        if fnmatch.fnmatchcase(key, pattern):
            hit = multiplier
    return hit


def log_layer_rule_report(rules, keys, log_cb, scope: str) -> None:
    """Say, per rule, how many tensors it matches in `scope` — and warn about rules that match none.
    A pattern with a typo (or a missing ``model.diffusion_model.`` prefix) otherwise does nothing, silently."""
    if not rules:
        return
    keys = list(keys)
    log_cb(f'Layer rules: {len(rules)} rule(s); later rules override earlier ones')
    for pattern, multiplier in rules:
        n = sum(1 for k in keys if fnmatch.fnmatchcase(k, pattern))
        if n:
            log_cb(f'  {pattern} = {multiplier:g}  ->  {n} tensor(s) in {scope}')
        else:
            log_cb(f'⚠ Layer rule "{pattern} = {multiplier:g}" matches no tensor in {scope} — it has no effect. '
                   f'Patterns must match the complete tensor name, e.g. model.diffusion_model.middle_block.*')


def sf_header(path) -> dict:
    """Parsed safetensors header. Bounded (see guards.read_safetensors_header):
    raises ValueError on a non-safetensors file instead of trying to read a
    garbage-sized header into memory."""
    return guards.read_safetensors_header(path)


def _check_inputs(*paths) -> None:
    """Validate every .safetensors input up front (clear ValueError for a damaged / truncated file) so a job
    never starts, opens handles and then dies half-way with a raw library error."""
    for p in paths:
        if p is not None and str(p).lower().endswith('.safetensors'):
            sf_header(p)


def peek_keys(path, n: Optional[int] = None):
    """Tensor names from a safetensors header ([] if unreadable). NOT cached: key lists are large
    (~0.3 MB per SDXL-sized file) — callers that only need a classification use _classify()."""
    try:
        hdr = sf_header(path)
        keys = [k for k in hdr if k != '__metadata__']
        return keys[:n] if n else keys
    except Exception:
        return []


def _mostly_vae_keys(keys) -> bool:
    """True when (nearly) every tensor is a VAE tensor. Real VAE files often carry a few stray keys
    (e.g. 'loss.*' discriminator weights in kl-f8 VAEs, 'model_ema.decay'), so a strict all() test
    hid them from every VAE dropdown; 90 % + at least one encoder/decoder tensor is robust."""
    if not keys:
        return False
    vae = sum(1 for k in keys if k.startswith(_VAE_PREFIXES))
    has_core = any(('encoder.' in k or 'decoder.' in k) and k.startswith(_VAE_PREFIXES) for k in keys)
    return has_core and vae >= 0.9 * len(keys)


@lru_cache(maxsize=2048)
def _classify_cached(path_str: str, mtime_ns: int, size: int) -> tuple:
    """-> (n_keys, looks_like_full_checkpoint, looks_like_lora, every_key_is_a_vae_key): four small
    values per file, so the cache stays a few hundred KB however many models you have."""
    keys = peek_keys(path_str)
    mostly_vae = _mostly_vae_keys(keys)
    return (len(keys),
            (not mostly_vae) and any(k.startswith(_FULL_CKPT_PREFIXES) for k in keys),
            _keys_look_like_lora(keys),
            mostly_vae)


def _classify(p):
    try:
        st = Path(p).stat()
        return _classify_cached(str(p), st.st_mtime_ns, st.st_size)
    except Exception:
        return None


_LORA_MARKERS = ('lora_down', 'lora_up', 'lora_a', 'lora_b', 'lokr_w1', 'lokr_w2',
                 'hada_w1_a', 'hada_w2_a', 'diff_b')
# Checkpoints are seen in several ecosystems.  The original test only recognised
# the old LDM prefixes, which made normal Diffusers and ComfyUI exports vanish.
_FULL_CKPT_PREFIXES = ('model.diffusion_model.', 'conditioner.', 'cond_stage_model.',
                       'model_ema.', 'unet.',
                       'text_encoder.', 'text_encoder_2.', 'transformer.')
_VAE_PREFIXES = ('encoder.', 'decoder.', 'quant_conv.', 'post_quant_conv.', VAE_PFX,
                 'vae.encoder.', 'vae.decoder.', 'vae.quant_conv.', 'vae.post_quant_conv.')
_VAE_STRAY_PREFIXES = ('loss.', 'model_ema', 'first_stage_model.loss.')
_MBQ_FORMAT = 'model-breeder-int8-v1'


def _keys_look_like_lora(keys) -> bool:
    return any(any(m in k.lower() for m in _LORA_MARKERS) for k in keys)


def is_quantized_archive(p: Path) -> bool:
    """True for Model Breeder's reversible INT8 archive, never a runnable SD checkpoint."""
    try:
        return sf_header(p).get('__metadata__', {}).get('model_breeder_format') in ('model-breeder-int8-v1', 'model-breeder-quant-v2')
    except Exception:
        return False


def is_lora_file(p: Path) -> bool:
    c = _classify(p)
    return bool(c and c[2])


def is_vae_file(p: Path) -> bool:
    """Decide from the tensor names first; the filename is only a tie-break.
    (Judging by name alone mislabelled any checkpoint with "vae" in its name — e.g.
    'model_vae-baked.safetensors' — as a VAE, hiding it from every checkpoint dropdown.)"""
    name_has_vae = 'vae' in Path(p).name.lower()
    c = _classify(p)
    if not c or c[0] == 0:
        return name_has_vae                    # unreadable header (e.g. a .pt): name only
    if c[1] or c[2]:
        return False                           # a full checkpoint or a LoRA, whatever it is called
    return True if c[3] else name_has_vae      # all-VAE keys, or an unusual layout: trust an explicit name


def _glob_ci(folder: Path, *patterns):
    """Case-insensitive glob (Windows is case-insensitive but this keeps
    behaviour identical on Linux/macOS): finds Model.SafeTensors too."""
    wanted = {pat.lower().lstrip('*') for pat in patterns}
    try:
        return [f for f in folder.iterdir()
                if f.is_file() and f.suffix.lower() in wanted and not f.name.startswith('.')]
    except OSError:
        return []


def list_checkpoints(folder) -> list:
    folder = Path(folder)
    return sorted((f.name for f in _glob_ci(folder, '*.safetensors', '*.ckpt')
                   if not is_quantized_archive(f) and not is_lora_file(f) and not is_vae_file(f)), key=str.lower)


def list_loras(folder) -> list:
    folder = Path(folder)
    return sorted((f.name for f in _glob_ci(folder, '*.safetensors')
                   if not is_quantized_archive(f) and is_lora_file(f)), key=str.lower)


def _acceptable_in_vae_folder(f: Path) -> bool:
    """Anything the user put in the VAE folder is a VAE candidate unless its tensors clearly say it is
    a LoRA, a full checkpoint or a quantized archive. (The old rule demanded an exact tensor layout or
    the word 'vae' in the file name, so many real VAEs — and every .pt/.ckpt VAE — were invisible.)"""
    if f.suffix.lower() == '.safetensors':
        if is_quantized_archive(f):
            return False
        c = _classify(f)
        if c and c[0] and (c[1] or c[2]):
            return False
    return True


def list_vaes(folder) -> list:
    folder = Path(folder)
    return sorted((f.name for f in _glob_ci(folder, '*.safetensors', '*.ckpt', '*.pt', '*.pth')
                   if _acceptable_in_vae_folder(f)), key=str.lower)


def list_quantized_archives(folder) -> list:
    folder = Path(folder)
    return sorted((f.name for f in _glob_ci(folder, '*.safetensors') if is_quantized_archive(f)), key=str.lower)


def list_local_dirs(folder) -> list:
    """Subdirectory names directly under `folder` — used for local diffusers-
    format snapshots (input/diffusers_repos/<name>/) and local text-encoder
    folders (input/text_encoders/<name>/), both of which need a full folder
    (weights + tokenizer/config), not a single file."""
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(d.name for d in folder.iterdir() if d.is_dir() and not d.name.startswith('.'))


def detect_arch(path) -> str:
    """Return 'sdxl', 'sd15', or 'unknown' from the first ~60 header keys."""
    try:
        keys = peek_keys(path, 60)
        if any('conditioner' in k for k in keys):
            return 'sdxl'
        if any('cond_stage_model' in k for k in keys):
            return 'sd15'
    except Exception:
        pass
    return 'unknown'


# Legacy pickle checkpoints can execute arbitrary code when loaded. They are
# only ever loaded with weights_only=True unless the user explicitly opts in
# (webui-user.bat: --allow-unsafe-ckpt, or MODEL_BREEDER_ALLOW_UNSAFE_PICKLE=1).
ALLOW_UNSAFE_PICKLE = os.environ.get('MODEL_BREEDER_ALLOW_UNSAFE_PICKLE', '').strip().lower() in ('1', 'true', 'yes')
PICKLE_SUFFIXES = ('.ckpt', '.pt', '.pth', '.bin')


def set_allow_unsafe_pickle(flag: bool) -> None:
    global ALLOW_UNSAFE_PICKLE
    ALLOW_UNSAFE_PICKLE = bool(flag)


def load_any(path, security_log: Optional[Callable[[str], None]] = None):
    """Returns (handle_or_dict, mode) where mode is 'handle' (streamed
    safetensors) or 'dict' (fully loaded, for .ckpt/.pt)."""
    path = Path(path)
    _check_inputs(path)
    try:
        h = safe_open(str(path), framework='pt', device='cpu')
        _ = len(list(h.keys()))
        return h, 'handle'
    except Exception:
        pass
    if path.suffix.lower() in PICKLE_SUFFIXES:
        try:
            sd = torch.load(str(path), map_location='cpu', weights_only=True)
        except Exception as e_safe:
            if not ALLOW_UNSAFE_PICKLE:
                raise ValueError(
                    f'{path.name} is a legacy pickle checkpoint that could not be loaded in safe '
                    f'mode ({type(e_safe).__name__}). Convert it to .safetensors, or — only if you '
                    f'fully trust where the file came from — enable unsafe loading by adding '
                    f'--allow-unsafe-ckpt to COMMANDLINE_ARGS in webui-user.bat.') from e_safe
            if security_log:
                security_log(
                    f'⚠ SECURITY: {path.name} could not be loaded safely (weights_only=True failed) '
                    f'— loading with the legacy pickle path because you enabled unsafe loading. '
                    f'A malicious file can execute arbitrary code here.')
            sd = torch.load(str(path), map_location='cpu', weights_only=False)
        if isinstance(sd, dict) and 'state_dict' in sd:
            sd = sd['state_dict']
        if not isinstance(sd, dict):
            raise ValueError(f'{path.name}: unexpected checkpoint structure ({type(sd).__name__})')
        sd = {k: v for k, v in sd.items() if hasattr(v, 'shape')}
        return sd, 'dict'
    return st_load_file(str(path), device='cpu'), 'dict'


def hkeys(h, m):
    return list(h.keys())


def hget(h, m, k):
    return h[k] if m == 'dict' else h.get_tensor(k)


def nan_safe(t, fp16: bool):
    if not torch.is_floating_point(t):
        return t
    t = torch.nan_to_num(t.float(), nan=0.0, posinf=65504.0, neginf=-65504.0).clamp(-65504.0, 65504.0)
    return t.half() if fp16 else t


def key_seed(key: str, base_seed: int) -> int:
    return (int(base_seed) + zlib.crc32(key.encode('utf-8'))) & 0xffffffff


def dare_mask(shape, keep_prob: float, seed: int):
    g = torch.Generator(device='cpu')
    g.manual_seed(seed)
    return torch.rand(shape, generator=g) < keep_prob


def clipxor_mask(delta, keep_prob: float):
    flat = delta.abs().flatten()
    n = flat.numel()
    k = max(1, int(round(keep_prob * n)))
    if k >= n:
        return torch.ones_like(delta, dtype=torch.bool)
    # k-th largest == (n-k+1)-th smallest. kthvalue needs O(n) memory, whereas
    # topk(k ~ n) would materialise k values AND k int64 indices (up to 9x the tensor).
    thresh = torch.kthvalue(flat, n - k + 1).values
    return delta.abs() >= thresh


def dare_delta(ta, tb, eff_alpha, droprate, seed, key, clip_max, use_magnitude_mask=False):
    delta = tb - ta
    keep_prob = max(1.0 - float(droprate), 1e-6)
    if droprate <= 1e-9:
        scaled = delta
    else:
        mask = (clipxor_mask(delta, keep_prob) if use_magnitude_mask
                else dare_mask(delta.shape, keep_prob, key_seed(key, seed)))
        scaled = delta * mask.float() / keep_prob
    t = ta + eff_alpha * scaled
    return t.clamp(-clip_max, clip_max)


def ties_merge(ta, tb, tc, eff, trim):
    """TIES merge (trim, elect sign, disjoint mean) with A as the base model.

    Each fine-tune's change from A is trimmed to its largest-magnitude entries (`trim` = fraction of the
    smallest changes dropped), then, with two fine-tunes (B and C), the sign with the most total mass wins
    and only changes that agree with it are averaged — that is what reduces interference between models.
    With only B this is a trimmed Add Difference. `eff` scales the combined change (1 = full)."""
    keep = max(1.0 - float(trim), 1e-6)
    vecs = []
    for other in (tb, tc):
        if other is None:
            continue
        d = other - ta
        if trim > 1e-9:
            d = d * clipxor_mask(d, keep).to(d.dtype)
        vecs.append(d)
    if len(vecs) == 1:
        merged = vecs[0]
    else:
        sign = torch.sign(vecs[0] + vecs[1])
        agree = [(torch.sign(v) == sign) & (v != 0) for v in vecs]
        num = vecs[0] * agree[0] + vecs[1] * agree[1]
        cnt = (agree[0].to(num.dtype) + agree[1].to(num.dtype)).clamp(min=1.0)
        merged = num / cnt
    return ta + eff * merged


PRESERVE_NORM_MAX_SCALE = 1.5


def preserve_norm(t, parts):
    """Blending dissimilar weights shrinks their magnitude (triangle inequality), which shows up as washed-out
    or muddy results. Rescale the blend back to the weighted average of the sources' norms.

    `parts` = [(weight, norm), ...] with weights in [0, 1] summing to 1 — anything else (extrapolation,
    deltas) is left alone. Only matrices/convolutions (ndim >= 2) are touched, never biases or norm layers,
    and the boost is capped so near-cancelling blends cannot explode. Returns (tensor, factor_applied)."""
    if t.ndim < 2 or not parts:
        return t, 1.0
    if any(w < -1e-6 or w > 1.0 + 1e-6 for w, _ in parts) or abs(sum(w for w, _ in parts) - 1.0) > 1e-3:
        return t, 1.0
    target = sum(w * n for w, n in parts)
    cur = float(torch.linalg.vector_norm(t))
    if cur < 1e-8 or target < 1e-8:
        return t, 1.0
    f = min(max(target / cur, 1.0), PRESERVE_NORM_MAX_SCALE)
    if f <= 1.0 + 1e-4:
        return t, 1.0
    return t * f, f


def preflight_scan(handle, mode, label, log, path=None, cancel_token=None):
    bad = []
    int_dtypes = {'I32', 'I64', 'U8', 'I8', 'BOOL'}
    skip_set = set()
    if mode == 'handle' and path is not None:
        try:
            hdr = sf_header(path)
            skip_set = {k for k, v in hdr.items() if k != '__metadata__'
                        and v.get('dtype', 'F32') in int_dtypes}
        except Exception:
            pass
    for k in hkeys(handle, mode):
        if cancel_token is not None:
            cancel_token.check()
        if k in skip_set:
            continue
        t = hget(handle, mode, k)
        if torch.is_floating_point(t) and (torch.isnan(t).any() or torch.isinf(t).any()):
            bad.append(k)
    if bad:
        log(f'⚠ Pre-flight [{label}]: {len(bad)} NaN/Inf tensor(s) found — will sanitise')
    else:
        log(f'  Pre-flight [{label}]: clean')
    return bad


def postflight_scan(out_path: Path, log):
    bad = []
    n_total = 0
    with safe_open(str(out_path), framework='pt', device='cpu') as h:
        for k in h.keys():
            n_total += 1
            t = h.get_tensor(k)
            if torch.is_floating_point(t) and (torch.isnan(t).any() or torch.isinf(t).any()):
                bad.append(k)
    if bad:
        try:
            out_path.unlink()
        except Exception:
            pass
        raise RuntimeError(f'Post-flight: {len(bad)} NaN/Inf tensor(s) found in output — file deleted.')
    log(f'  Post-flight: all {n_total} tensors clean')


# ─────────────────────────────────────────────────────────────────────────
# Safe storage conversion / quantization
# ─────────────────────────────────────────────────────────────────────────
def _stream_safetensors(out_path: Path, specs: list, metadata: dict, produce,
                        progress_cb, log_cb, cancel_token=None) -> None:
    """Write known tensor specs without ever holding a whole checkpoint in RAM.

    ``produce(key)`` returns the tensor for a declared header entry.  Keeping
    this low-level writer here lets conversion use the same atomic-output
    contract as merging instead of falling back to safetensors.save_file(),
    which needs a complete state dict in memory.
    """
    out_path = Path(out_path)
    tmp_out = guards.partial_path(out_path)
    offset, hdr = 0, {'__metadata__': metadata}
    for key, dtype, shape in specs:
        nbytes = _nbytes(dtype, shape)
        hdr[key] = {'dtype': dtype, 'shape': shape, 'data_offsets': [offset, offset + nbytes]}
        offset += nbytes
    payload = json.dumps(hdr, separators=(',', ':')).encode('utf-8')
    payload += b' ' * ((8 - len(payload) % 8) % 8)
    try:
        with open(tmp_out, 'wb') as raw:
            fout = _DurableWriter(raw)
            fout.write(struct.pack('<Q', len(payload)))
            fout.write(payload)
            total = max(1, len(specs))
            for i, (key, dtype, shape) in enumerate(specs, 1):
                if cancel_token is not None:
                    cancel_token.check()
                tensor = produce(key)
                if list(tensor.shape) != list(shape):
                    raise ValueError(f'Writer shape changed for {key!r}')
                # A uint8 view preserves the exact storage bytes for every
                # safetensors dtype, including BF16, without a numpy dtype gap.
                raw_bytes = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                if len(raw_bytes) != _nbytes(dtype, shape):
                    raise ValueError(f'Writer byte count changed for {key!r}')
                fout.write(raw_bytes)
                progress_cb(int(i * 100 / total))
            fout.final_sync()
        guards.replace_with_retry(tmp_out, out_path)
    except Exception:
        guards.unlink_quiet(tmp_out)
        raise


def _to_f16_clamped(t):
    """Cast a floating tensor to FP16 without letting a finite value overflow to +/-inf (FP16 tops out at
    65504; BF16/FP32 sources can hold far larger numbers). An existing NaN stays NaN — hiding that is not
    this function's job — but no *new* infinities are created by the conversion."""
    return t.float().clamp(-65504.0, 65504.0).to(torch.float16)


def convert_checkpoint_fp16(source, out_path, progress_cb, log_cb, cancel_token=None) -> None:
    """Create a normal, broadly compatible FP16 safetensors checkpoint.

    This is a storage conversion, not a graph quantizer: every floating tensor
    becomes F16 and integer tensors are copied unchanged, so SD loaders can
    still open the result.  BF16 inputs do not become smaller (both are 2 B),
    but FP32 inputs normally halve their weight payload.
    """
    source, out_path = Path(source), Path(out_path)
    if source.suffix.lower() != '.safetensors':
        raise ValueError('FP16 conversion accepts .safetensors files only; legacy pickle checkpoints are not read here.')
    header = sf_header(source)
    if is_quantized_archive(source):
        raise ValueError('This is already a Model Breeder INT8 archive. Dequantize it before making a standard checkpoint.')
    entries = [(k, v) for k, v in header.items() if k != '__metadata__']
    if not entries:
        raise ValueError(f'{source.name} has no tensors.')
    specs = [(k, ('F16' if v['dtype'] not in NONFLOAT_DTYPES else v['dtype']), v['shape']) for k, v in entries]
    est = sum(_nbytes(dtype, shape) for _k, dtype, shape in specs)
    guards.check_disk_space(out_path.parent, est, 'the FP16 checkpoint')
    meta = dict(header.get('__metadata__') or {})
    meta.update({'model_breeder_tool': 'FP16 converter', 'source_file': source.name,
                 'converted_at': datetime.now(timezone.utc).isoformat()})
    log_cb(f'Converting {len(specs)} tensors to standard FP16 safetensors…')
    with safe_open(str(source), framework='pt', device='cpu') as handle:
        def produce(key):
            t = handle.get_tensor(key)
            return _to_f16_clamped(t) if torch.is_floating_point(t) else t
        _stream_safetensors(out_path, specs, meta, produce, progress_cb, log_cb, cancel_token)
    log_cb(f'  wrote compatible FP16 checkpoint -> {out_path.name}')


def quantize_checkpoint_int8(source, out_path, progress_cb, log_cb, cancel_token=None) -> None:
    """Create Model Breeder's reversible per-tensor symmetric INT8 archive.

    This deliberately is *not* presented as a standard SD checkpoint: generic
    Diffusers/A1111/ComfyUI loaders expect floating weight tensors and have no
    shared convention for scales.  The output stores a scale tensor for each
    floating input and can be restored with :func:`dequantize_int8_archive`.
    """
    source, out_path = Path(source), Path(out_path)
    if source.suffix.lower() != '.safetensors':
        raise ValueError('INT8 archives accept .safetensors files only; legacy pickle checkpoints are not read here.')
    header = sf_header(source)
    if is_quantized_archive(source):
        raise ValueError('This file is already a Model Breeder INT8 archive.')
    entries = [(k, v) for k, v in header.items() if k != '__metadata__']
    if not entries:
        raise ValueError(f'{source.name} has no tensors.')
    scale_keys = {f'__mbq_scale__.{k}' for k, _v in entries}
    original_keys = {k for k, _v in entries}
    if scale_keys & original_keys:
        raise ValueError('Input uses the reserved __mbq_scale__. tensor namespace.')
    specs = []
    for key, entry in entries:
        if entry['dtype'] in NONFLOAT_DTYPES:
            specs.append((key, entry['dtype'], entry['shape']))
        else:
            specs.extend(((key, 'I8', entry['shape']), (f'__mbq_scale__.{key}', 'F32', [1])))
    est = sum(_nbytes(dtype, shape) for _k, dtype, shape in specs)
    guards.check_disk_space(out_path.parent, est, 'the INT8 archive')
    meta = dict(header.get('__metadata__') or {})
    meta.update({'model_breeder_format': _MBQ_FORMAT, 'model_breeder_tool': 'INT8 archive',
                 'source_file': source.name, 'quantization': 'symmetric per-tensor int8; scale = absmax / 127',
                 'converted_at': datetime.now(timezone.utc).isoformat()})
    log_cb(f'Quantizing {len(entries)} tensors to reversible INT8 storage…')
    with safe_open(str(source), framework='pt', device='cpu') as handle:
        def produce(key):
            if key.startswith('__mbq_scale__.'):
                original = handle.get_tensor(key[len('__mbq_scale__.'):]).float()
                scale = float(original.abs().max().item()) / 127.0 if original.numel() else 1.0
                return torch.tensor([scale if scale > 0 and math.isfinite(scale) else 1.0], dtype=torch.float32)
            t = handle.get_tensor(key)
            if not torch.is_floating_point(t):
                return t
            x = torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0)
            scale = float(x.abs().max().item()) / 127.0 if x.numel() else 1.0
            if not scale or not math.isfinite(scale):
                scale = 1.0
            return torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
        _stream_safetensors(out_path, specs, meta, produce, progress_cb, log_cb, cancel_token)
    log_cb(f'  wrote Model Breeder INT8 archive -> {out_path.name} (not a directly loadable SD checkpoint)')


def dequantize_int8_archive(source, out_path, progress_cb, log_cb, cancel_token=None) -> None:
    """Restore an INT8 archive to a conventional FP16 safetensors checkpoint."""
    source, out_path = Path(source), Path(out_path)
    header = sf_header(source)
    if not is_quantized_archive(source):
        raise ValueError('This is not a Model Breeder INT8 archive.')
    entries = [(k, v) for k, v in header.items() if k != '__metadata__' and not k.startswith('__mbq_scale__.')]
    specs = [(k, ('F16' if v['dtype'] == 'I8' and f'__mbq_scale__.{k}' in header else v['dtype']), v['shape'])
             for k, v in entries]
    guards.check_disk_space(out_path.parent, sum(_nbytes(d, s) for _k, d, s in specs), 'the restored checkpoint')
    meta = dict(header.get('__metadata__') or {})
    meta.pop('model_breeder_format', None)
    meta.update({'model_breeder_tool': 'INT8 archive restore', 'source_file': source.name,
                 'restored_at': datetime.now(timezone.utc).isoformat()})
    with safe_open(str(source), framework='pt', device='cpu') as handle:
        def produce(key):
            t = handle.get_tensor(key)
            scale_name = f'__mbq_scale__.{key}'
            if scale_name in header:
                return _to_f16_clamped(t.float() * handle.get_tensor(scale_name).float().item())
            return t
        _stream_safetensors(out_path, specs, meta, produce, progress_cb, log_cb, cancel_token)
    log_cb(f'  restored FP16 checkpoint -> {out_path.name}')


# ─────────────────────────────────────────────────────────────────────────
# Multi-format quantization: BF16, FP8 (E4M3 / E5M2, plain or scaled), NVFP4, INT4
# ─────────────────────────────────────────────────────────────────────────
_MBQ_V2 = 'model-breeder-quant-v2'
_MBQ_FORMATS = (_MBQ_FORMAT, _MBQ_V2)

QUANT_MODES = {
    # id: (label, output kind, short description)
    'bf16':       ('BF16 checkpoint', 'plain',
                   'Every floating tensor stored as BF16 (same size as FP16, wider range). Loads like any checkpoint.'),
    'fp8_e4m3':   ('FP8 E4M3 (direct cast)', 'plain',
                   'Large weight matrices cast straight to FP8 E4M3 (~50% of FP16). Loaded and up-cast by ComfyUI/Forge '
                   'style loaders; no scales are stored.'),
    'fp8_e5m2':   ('FP8 E5M2 (direct cast)', 'plain',
                   'Like E4M3 but wider range / fewer mantissa bits. Usually a little lossier on weights; E4M3 is preferred.'),
    'fp8_scaled': ('FP8 E4M3 scaled (ComfyUI-style layout)', 'archive',
                   'FP8 E4M3 with a per-tensor scale (`.weight_scale`) and `.comfy_quant` marker, the mixed-precision '
                   'layout ComfyUI uses. Noticeably more accurate than a direct cast.'),
    'nvfp4':      ('NVFP4 (4-bit, 16-value blocks)', 'archive',
                   'NVIDIA NVFP4 numerics: E2M1 4-bit values, FP8 E4M3 scale per 16 values, FP32 global scale. ~28% of FP16. '
                   'Scales are stored row-major (not hardware-swizzled).'),
    'int4':       ('INT4 grouped (Model Breeder archive)', 'archive',
                   'Symmetric 4-bit integers with an FP16 scale per 32 values. ~28% of FP16. Restore before use.'),
}
_FP8_MAX = {'fp8_e4m3': 448.0, 'fp8_scaled': 448.0, 'fp8_e5m2': 57344.0}
_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_NVFP4_BLOCK, _INT4_GROUP = 16, 32
_Q_MIN_NUMEL = 4096
# Layers kept in 16-bit when "keep sensitive layers" is on: norms, embeddings, the first/last convs and
# the VAE are where low-bit rounding visibly hurts, and together they are a tiny share of the file size.
_SENSITIVE_MARKERS = ('norm', 'embed', 'time_', 'label_emb', 'pos_', 'position', 'conv_in', 'conv_out',
                      'input_blocks.0.0.', '.out.0.', '.out.2.', 'final_layer', 'proj_out', 'first_stage_model.')


# Krea 2 / Z-Image / Anima: the small tensors that steer every block (modulation, embedders, time/text MLPs, pad
# tokens, Anima's LLM adapter) are kept at full precision, like the SD equivalents above. Matched on the key without
# its prefix; entries ending in '.' also match the start of the key ('first.' = Krea 2's image embedder).
_DIT_SENSITIVE = ('.mod.', 'modulation', 'adaln', 'tmlp', 'tproj', 'txtmlp', 'time_mod', 'time_embed', 'x_embedder',
                  'cap_embedder', 't_embedder', 'img_in', 'txt_in', 'pad_token', 'llm_adapter', 'text_conditioner',
                  'txtfusion.projector', 'text_fusion.projector')
_DIT_SENSITIVE_START = ('first.', 'last.')


def _dit_sensitive(key: str) -> bool:
    k = dit.strip_prefix(key.lower())[1]
    return k.startswith(_DIT_SENSITIVE_START) or any(m in k for m in _DIT_SENSITIVE)


def _fp8_dtype(mode):
    name = 'float8_e5m2' if mode == 'fp8_e5m2' else 'float8_e4m3fn'
    dt = getattr(torch, name, None)
    if dt is None:
        raise RuntimeError(f'This PyTorch ({torch.__version__}) has no {name}; upgrade PyTorch 2.1 or newer to write FP8.')
    return dt


def _fp8_name(mode):
    return 'F8_E5M2' if mode == 'fp8_e5m2' else 'F8_E4M3'


def _clean(t):
    return torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0)


def _q_fp8_scaled(x, mode):
    x = _clean(x)
    mx = _FP8_MAX[mode]
    amax = float(x.abs().max().item()) if x.numel() else 0.0
    scale = amax / mx if amax > 0 and math.isfinite(amax) else 1.0
    q = (x / scale).clamp(-mx, mx).to(_fp8_dtype(mode))
    return q, torch.tensor(scale, dtype=torch.float32)


def _dq_fp8_scaled(q, scale):
    return q.float() * scale.float().reshape(())


def _pack_nibbles(nib):
    """[rows, cols] uint8 values 0..15 -> [rows, cols/2] bytes, first element in the low nibble."""
    return (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()


def _unpack_nibbles(packed):
    out = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.uint8)
    out[:, 0::2] = packed & 0x0F
    out[:, 1::2] = packed >> 4
    return out


def _q_nvfp4(x):
    """x: float [rows, cols], cols % 16 == 0 -> (packed uint8, block scales E4M3, global scale F32)."""
    x = _clean(x)
    rows, cols = x.shape
    blocks = x.view(rows, cols // _NVFP4_BLOCK, _NVFP4_BLOCK)
    amax = float(x.abs().max().item()) if x.numel() else 0.0
    gscale = amax / (6.0 * 448.0) if amax > 0 and math.isfinite(amax) else 1.0
    bmax = blocks.abs().amax(dim=-1)
    sc8 = (bmax / 6.0 / gscale).clamp(max=448.0).to(_fp8_dtype('fp8_e4m3'))
    eff = sc8.float() * gscale
    safe = torch.where(eff > 0, eff, torch.ones_like(eff)).unsqueeze(-1)
    y = (blocks / safe).clamp(-6.0, 6.0)
    idx = torch.bucketize(y.abs(), torch.tensor(_E2M1_BOUNDS)).to(torch.uint8)
    nib = (idx | ((y < 0).to(torch.uint8) << 3)).view(rows, cols)
    return _pack_nibbles(nib), sc8, torch.tensor([gscale], dtype=torch.float32)


def _dq_nvfp4(packed, sc8, gscale):
    nib = _unpack_nibbles(packed)
    grid = torch.tensor(_E2M1_GRID)
    val = grid[(nib & 7).long()] * torch.where((nib & 8) > 0, -1.0, 1.0)
    rows, cols = val.shape
    eff = sc8.float() * gscale.float().reshape(())
    return (val.view(rows, cols // _NVFP4_BLOCK, _NVFP4_BLOCK) * eff.unsqueeze(-1)).view(rows, cols)


def _q_int4(x):
    x = _clean(x)
    rows, cols = x.shape
    g = x.view(rows, cols // _INT4_GROUP, _INT4_GROUP)
    sc = (g.abs().amax(dim=-1) / 7.0).clamp(min=1e-8).to(torch.float16)
    q = torch.round(g / sc.float().unsqueeze(-1)).clamp(-7, 7) + 8
    return _pack_nibbles(q.to(torch.uint8).view(rows, cols)), sc


def _dq_int4(packed, sc):
    nib = _unpack_nibbles(packed).float() - 8.0
    rows, cols = nib.shape
    return (nib.view(rows, cols // _INT4_GROUP, _INT4_GROUP) * sc.float().unsqueeze(-1)).view(rows, cols)


def _group_for(mode):
    return {'nvfp4': _NVFP4_BLOCK, 'int4': _INT4_GROUP}.get(mode)


def quant_plan(header: dict, mode: str, keep_sensitive: bool = True) -> dict:
    """Decide, per tensor, whether it is quantized. Returns {key: True/False} for float tensors only."""
    plan = {}
    is_dit = dit.detect([k for k in header if k != '__metadata__']) is not None
    for key, v in header.items():
        if key == '__metadata__' or v['dtype'] in NONFLOAT_DTYPES:
            continue
        shape, n = v['shape'], math.prod(v['shape'])
        ok = len(shape) >= 2 and n >= _Q_MIN_NUMEL
        if ok and keep_sensitive and (any(m in key.lower() for m in _SENSITIVE_MARKERS)
                                      or (is_dit and _dit_sensitive(key))):
            ok = False
        if ok and mode == 'fp8_scaled' and not key.endswith('.weight'):
            ok = False
        grp = _group_for(mode)
        if ok and grp and (n // shape[0]) % grp:
            ok = False
        plan[key] = ok
    return plan


def _passthrough_dtype(dt):
    return dt if dt in ('F16', 'BF16') else 'F16'


def quantize_checkpoint(source, out_path, mode, progress_cb, log_cb, cancel_token=None, keep_sensitive=True) -> dict:
    """Write a quantized copy of a .safetensors checkpoint in one of QUANT_MODES. Streams one tensor at a
    time, so multi-GB / 12B-parameter models never have to fit in RAM. Returns size/error statistics."""
    source, out_path = Path(source), Path(out_path)
    if mode not in QUANT_MODES:
        raise ValueError(f'Unknown quantization mode: {mode}')
    if source.suffix.lower() != '.safetensors':
        raise ValueError('Quantization accepts .safetensors files only; legacy pickle checkpoints are not read here.')
    if is_quantized_archive(source):
        raise ValueError('This file is already a Model Breeder quantized archive. Restore it to FP16 first.')
    header = sf_header(source)
    entries = [(k, v) for k, v in header.items() if k != '__metadata__']
    if not entries:
        raise ValueError(f'{source.name} has no tensors.')
    label, kind, _desc = QUANT_MODES[mode]
    if mode in _FP8_MAX:
        _fp8_dtype(mode)                    # fail early on a PyTorch without FP8
    plan = quant_plan(header, mode, keep_sensitive) if mode != 'bf16' else {}
    names = set(header)
    specs, side = [], {}                    # side[out_key] = (kind, src_key)
    for key, v in entries:
        if v['dtype'] in NONFLOAT_DTYPES:
            specs.append((key, v['dtype'], v['shape']))
        elif mode == 'bf16':
            specs.append((key, 'BF16', v['shape']))
        elif not plan[key]:
            specs.append((key, _passthrough_dtype(v['dtype']), v['shape']))
        else:
            shape = v['shape']
            rows = shape[0]
            cols = math.prod(shape) // rows
            if mode in ('fp8_e4m3', 'fp8_e5m2'):
                specs.append((key, _fp8_name(mode), shape))
            elif mode == 'fp8_scaled':
                base = key[:-len('.weight')]
                extra = [(base + '.weight_scale', 'F32', []), (base + '.comfy_quant', 'U8', None)]
                if any(e[0] in names for e in extra):
                    raise ValueError(f'{source.name} already contains {base}.weight_scale / .comfy_quant tensors.')
                specs.append((key, _fp8_name(mode), shape))
                specs.append(extra[0])
                specs.append((extra[1][0], 'U8', [len(_comfy_marker('float8_e4m3fn'))]))
                side[extra[0][0]] = ('scale', key)
                side[extra[1][0]] = ('marker', key)
            else:
                if any(f'__mbq_{p}__.{key}' in names for p in ('scale', 'gscale', 'shape')):
                    raise ValueError('Input uses the reserved __mbq_ tensor namespace.')
                specs.append((key, 'U8', [rows, cols // 2]))
                sc_dtype, sc_shape = ('F8_E4M3', [rows, cols // _NVFP4_BLOCK]) if mode == 'nvfp4' \
                    else ('F16', [rows, cols // _INT4_GROUP])
                specs.append((f'__mbq_scale__.{key}', sc_dtype, sc_shape))
                side[f'__mbq_scale__.{key}'] = ('scale', key)
                if mode == 'nvfp4':
                    specs.append((f'__mbq_gscale__.{key}', 'F32', [1]))
                    side[f'__mbq_gscale__.{key}'] = ('gscale', key)
                specs.append((f'__mbq_shape__.{key}', 'I32', [len(shape)]))
                side[f'__mbq_shape__.{key}'] = ('shape', key)
    est = sum(_nbytes(d, s) for _k, d, s in specs)
    guards.check_disk_space(out_path.parent, est, f'the {label} file')
    n_q = sum(1 for ok in plan.values() if ok)
    meta = dict(header.get('__metadata__') or {})
    meta.update({'model_breeder_tool': f'Quantizer: {label}', 'quant_mode': mode, 'source_file': source.name,
                 'keep_sensitive_layers': str(bool(keep_sensitive)).lower(),
                 'converted_at': datetime.now(timezone.utc).isoformat()})
    if kind == 'archive':
        meta['model_breeder_format'] = _MBQ_V2
    log_cb(f'{label}: {n_q} of {len(plan)} floating tensors quantized'
           f'{" (sensitive layers kept in 16-bit)" if keep_sensitive and mode != "bf16" else ""}.')
    if mode != 'bf16' and n_q == 0:
        log_cb('  ! No tensor qualified (all too small, 1-D or protected) — the output is just a 16-bit copy.')
    stats = {'quantized': n_q, 'float_tensors': len(plan), 'err2': 0.0, 'ref2': 0.0, 'bytes_out': est,
             'bytes_in': sum(_nbytes(v['dtype'], v['shape']) for _k, v in entries)}
    cache = {}
    with safe_open(str(source), framework='pt', device='cpu') as handle:
        def produce(key):
            if key in side:                                   # sidecar of a tensor produced just before
                skind, src = side[key]
                if skind == 'marker':
                    return torch.tensor(list(_comfy_marker('float8_e4m3fn')), dtype=torch.uint8)
                return cache[src][skind]
            t = handle.get_tensor(key)
            if not torch.is_floating_point(t):
                return t
            if mode == 'bf16':
                return t.float().to(torch.bfloat16)
            if not plan.get(key):
                return t if t.dtype in (torch.float16, torch.bfloat16) else _to_f16_clamped(t)
            shape = list(t.shape)
            ref = _clean(t)
            if mode in ('fp8_e4m3', 'fp8_e5m2'):
                mx = _FP8_MAX[mode]
                q = ref.clamp(-mx, mx).to(_fp8_dtype(mode))
                rec, parts = q.float(), {}
            elif mode == 'fp8_scaled':
                q, sc = _q_fp8_scaled(ref, mode)
                rec, parts = _dq_fp8_scaled(q, sc), {'scale': sc}
            else:
                flat = ref.reshape(shape[0], -1)
                if mode == 'nvfp4':
                    q, sc8, gs = _q_nvfp4(flat)
                    rec, parts = _dq_nvfp4(q, sc8, gs).reshape(shape), {'scale': sc8, 'gscale': gs}
                else:
                    q, sc = _q_int4(flat)
                    rec, parts = _dq_int4(q, sc).reshape(shape), {'scale': sc}
                parts['shape'] = torch.tensor(shape, dtype=torch.int32)
            stats['err2'] += float(((rec - ref) ** 2).sum().item())
            stats['ref2'] += float((ref ** 2).sum().item())
            cache.clear()
            cache[key] = parts
            return q
        _stream_safetensors(out_path, specs, meta, produce, progress_cb, log_cb, cancel_token)
    rel = math.sqrt(stats['err2'] / stats['ref2']) if stats['ref2'] > 0 else 0.0
    stats['rel_rmse'] = rel
    ratio = stats['bytes_out'] / max(1, stats['bytes_in'])
    log_cb(f'  size: {stats["bytes_in"] / 1e9:.2f} GB -> {stats["bytes_out"] / 1e9:.2f} GB ({ratio:.0%} of the source)')
    if n_q:
        log_cb(f'  quantization error on quantized tensors: {rel:.2%} relative RMSE')
    log_cb(f'  wrote {label} -> {out_path.name}')
    if kind == 'archive':
        log_cb('  (archive: restore it to FP16 on the Quantize tab before using it in a standard SD loader)')
    return stats


def _comfy_marker(fmt: str) -> bytes:
    return json.dumps({'format': fmt}, separators=(',', ':')).encode('utf-8')


def restore_quantized(source, out_path, progress_cb, log_cb, cancel_token=None) -> None:
    """Restore any Model Breeder quantized archive (INT8 v1, or v2: FP8 scaled / NVFP4 / INT4) to FP16."""
    source, out_path = Path(source), Path(out_path)
    header = sf_header(source)
    meta0 = header.get('__metadata__') or {}
    if meta0.get('model_breeder_format') == _MBQ_FORMAT:
        return dequantize_int8_archive(source, out_path, progress_cb, log_cb, cancel_token)
    if meta0.get('model_breeder_format') != _MBQ_V2:
        raise ValueError('This is not a Model Breeder quantized archive.')
    mode = meta0.get('quant_mode', '')
    if mode not in ('fp8_scaled', 'nvfp4', 'int4'):
        raise ValueError(f'Unsupported archive quantization mode: {mode!r}')

    def is_side(k):
        return k.startswith('__mbq_') or (mode == 'fp8_scaled' and k.endswith(('.weight_scale', '.comfy_quant')))

    def side_names(k):
        if mode == 'fp8_scaled':
            return k[:-len('.weight')] + '.weight_scale' if k.endswith('.weight') else None
        return f'__mbq_scale__.{k}'
    entries = [(k, v) for k, v in header.items() if k != '__metadata__' and not is_side(k)]
    quantized = {k for k, _v in entries if side_names(k) in header}
    with safe_open(str(source), framework='pt', device='cpu') as handle:
        shapes = {}
        if mode != 'fp8_scaled':
            for k in quantized:
                shapes[k] = [int(i) for i in handle.get_tensor(f'__mbq_shape__.{k}').tolist()]
        specs = [(k, 'F16' if k in quantized else v['dtype'], shapes.get(k, v['shape'])) for k, v in entries]
        guards.check_disk_space(out_path.parent, sum(_nbytes(d, s) for _k, d, s in specs), 'the restored checkpoint')
        meta = dict(meta0)
        for k in ('model_breeder_format', 'quant_mode', 'keep_sensitive_layers'):
            meta.pop(k, None)
        meta.update({'model_breeder_tool': 'Quantized archive restore', 'source_file': source.name,
                     'restored_at': datetime.now(timezone.utc).isoformat()})
        log_cb(f'Restoring {len(quantized)} {mode} tensors to FP16…')

        def produce(key):
            t = handle.get_tensor(key)
            if key not in quantized:
                return t
            if mode == 'fp8_scaled':
                rec = _dq_fp8_scaled(t, handle.get_tensor(side_names(key)))
            elif mode == 'nvfp4':
                rec = _dq_nvfp4(t, handle.get_tensor(side_names(key)), handle.get_tensor(f'__mbq_gscale__.{key}'))
            else:
                rec = _dq_int4(t, handle.get_tensor(side_names(key)))
            return _to_f16_clamped(rec.reshape(shapes.get(key, list(t.shape))))
        _stream_safetensors(out_path, specs, meta, produce, progress_cb, log_cb, cancel_token)
    log_cb(f'  restored FP16 checkpoint -> {out_path.name}')


# ─────────────────────────────────────────────────────────────────────────
# Checkpoint x Checkpoint Merger  (8 methods, per-block weights, VAE bake)
# ─────────────────────────────────────────────────────────────────────────
def _tensor_bytes(t) -> bytes:
    """Raw bytes of a tensor as safetensors stores them. A uint8 view is exact for every dtype, bfloat16 included
    (numpy has no bfloat16)."""
    t = t.detach().cpu().contiguous()
    return t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b''


def _check_dit_pair(what: str, info_a, info_b, pa, pb, pc=None, vae_path=None):
    """Refuse, with a plain reason, every combination that would give a broken Krea 2 / Z-Image / Anima file."""
    nm = lambda p: Path(p).name
    if info_a is None or info_b is None:
        good, other = (info_a, pb) if info_a else (info_b, pa)
        raise ValueError(f'{nm(other)} is not a {good.label} checkpoint, so it cannot be {what}d with the {good.label} file. '
                         f'Both models must be the same kind (Krea 2, Z-Image or Anima).')
    if info_a.arch != info_b.arch:
        raise ValueError(f'Different model types: {nm(pa)} is {info_a.label} but {nm(pb)} is {info_b.label}. '
                         f'They have different layers and cannot be {what}d.')
    if info_a.layout != info_b.layout:
        raise ValueError(f'{nm(pa)} and {nm(pb)} are both {info_a.label} but use different tensor naming '
                         f'({info_a.layout} vs {info_b.layout}). Use two files from the same source (both single-file / ComfyUI '
                         f'format, or both diffusers format).')
    if vae_path:
        raise ValueError(f'{info_a.label} files do not contain a VAE, so a VAE cannot be baked into them here. Leave the VAE empty.')
    for p in [pa, pb] + ([pc] if pc else []):
        try:
            why = dit.scaled_fp8_problem(dit.read_header(p))
        except Exception:
            why = None
        if why:
            raise ValueError(f'{nm(p)}: {why}')
    if pc:
        ic = dit.detect_file(pc)
        if ic is None or ic.arch != info_a.arch or ic.layout != info_a.layout:
            raise ValueError(f'{nm(pc)} (Model C) is not the same kind of {info_a.label} file as the other two.')


def merge_checkpoints(pa, pb, pc, alpha, mode, out_path, fp16, vae_path, bw_vec,
                       progress_cb, log_cb, base_pred='epsilon', merge_pred='epsilon',
                       clip_max=65504.0, beta=0.0, alpha_ratio_vec=None, beta_ratio_vec=None,
                       dare_seed=0, cancel_token=None, preflight=True, layer_rules=None, preserve_norm_opt=False,
                       out_dtype=None):
    """out_dtype: None = follow `fp16` (F16 / F32); 'F16' | 'BF16' | 'F32' to force one. Krea 2 / Z-Image / Anima files are
    bfloat16 models, so for those the default is BF16 (their native precision, half the size of F32, no fp16 overflow risk).
    preflight=False skips the full read of every input (a NaN/Inf scan). That scan is the safest
    default but costs a complete extra read of each file — minutes on a hard drive — and the finished
    output is scanned either way."""
    pa, pb = Path(pa), Path(pb)
    pc = Path(pc) if pc else None
    out_path = Path(out_path)
    open_handles = []
    tmp_out = guards.partial_path(out_path)   # never write straight over a good existing file

    # Transformer models (Krea 2 / Z-Image / Anima): same family, same naming, no 8-bit files, no VAE here.
    dinfo_a, dinfo_b = dit.detect_file(pa), dit.detect_file(pb)
    is_dit = bool(dinfo_a or dinfo_b)
    if is_dit:
        _check_dit_pair('merge', dinfo_a, dinfo_b, pa, pb, pc, vae_path)
    if out_dtype is None:
        out_dtype = 'BF16' if is_dit else ('F16' if fp16 else 'F32')
    if out_dtype not in ('F16', 'BF16', 'F32'):
        raise ValueError(f'Unknown output precision {out_dtype!r}')
    use_half = out_dtype == 'F16'

    # CRITIQUE.md A2/B1: refuse to start rather than fail halfway.
    guards.require_ram(768, 'a checkpoint merge')
    guards.check_disk_space(out_path.parent, guards.estimate_output_bytes(pa, pb, pc, vae_path, fp16=(out_dtype != 'F32')),
                             'the merged checkpoint')
    guards.sanity_check_block_weights(bw_vec, log_cb)

    def _load(p):
        h, m = load_any(p, security_log=log_cb)
        if m == 'handle':
            open_handles.append(h)
        elif m == 'dict':
            guards.require_ram(guards.estimate_ckpt_ram_mb(p), f'loading {Path(p).name} fully into RAM')
        return h, m

    try:
        if mode in (6, 7):
            mismatch = base_pred.strip().lower() != merge_pred.strip().lower()
            log_cb(f'  Pred type: A={base_pred}  B={merge_pred}'
                   + ('  (mismatch allowed under DARE/XDARE)' if mismatch else '  OK'))
        else:
            if base_pred.strip().lower() != merge_pred.strip().lower():
                raise ValueError(
                    f'Prediction type mismatch: A={base_pred!r} B={merge_pred!r}. '
                    f'Epsilon and V-Pred models encode noise in opposite directions and '
                    f'cannot be safely merged with this method — use DARE/XDARE to bridge them.')
            log_cb(f'  Pred type: A={base_pred}  B={merge_pred}  OK')

        if alpha_ratio_vec is None:
            alpha_ratio_vec = [alpha] * 20
        if beta_ratio_vec is None:
            beta_ratio_vec = [beta] * 20
        # NaN/inf here would not raise: it makes whole tensors NaN, which the output sanitiser then
        # quietly turns into the fallback tensor. Reject before any file is opened.
        guards.require_finite([alpha, beta], 'Alpha / beta')
        guards.require_finite(alpha_ratio_vec, 'Alpha block ratios')
        guards.require_finite(beta_ratio_vec, 'Beta block ratios')

        log_cb(f'Opening A: {pa.name}')
        fa, ma = _load(pa)
        log_cb(f'Opening B: {pb.name}')
        fb, mb = _load(pb)
        fc, mc = (_load(pc) if pc else (None, None))
        if pc:
            log_cb(f'Opening C: {pc.name}')

        ka, kb = set(hkeys(fa, ma)), set(hkeys(fb, mb))
        kc = set(hkeys(fc, mc)) if fc else set()
        all_keys = sorted(ka | kb)
        out_dtype_str = out_dtype
        log_cb(f'{len(all_keys)} keys · output {out_dtype_str}')
        layout = dit.Layout(all_keys) if is_dit else None
        if layout is not None:
            log_cb(f'  Model type: {dinfo_a.label} ({dinfo_a.layout} naming) — {layout.n_main} main blocks. Block weights: {dit.SLOT_HELP}')
        progress_cb(5)

        arch_a, arch_b = (dinfo_a.arch if dinfo_a else detect_arch(pa)), (dinfo_b.arch if dinfo_b else detect_arch(pb))
        if arch_a != 'unknown' and arch_b != 'unknown' and arch_a != arch_b:
            log_cb(f'⚠ Arch mismatch: A={arch_a}  B={arch_b} — keys unique to one model are copied verbatim')
        else:
            log_cb(f'  Arch: A={arch_a}  B={arch_b}  OK')

        if preflight:
            preflight_scan(fa, ma, pa.name, log_cb, path=pa, cancel_token=cancel_token)
            preflight_scan(fb, mb, pb.name, log_cb, path=pb, cancel_token=cancel_token)
            if fc is not None:
                preflight_scan(fc, mc, pc.name, log_cb, path=pc, cancel_token=cancel_token)
        else:
            log_cb('  Input pre-scan skipped (quick mode) — the finished file is still scanned.')

        stats = {c: {'n': 0, 'skip': 0, 'guard': 0, 'asum': 0.0, 'bsum': 0.0}
                 for c in ('text', 'input', 'mid', 'output', 'vae', 'other')}
        mismatched, c_missing = [], []      # reported after the merge: silent fallbacks are never acceptable

        vae_tensors = {}
        if vae_path:
            log_cb('Pre-loading VAE...')
            hv, mv = _load(vae_path)
            vkeys = hkeys(hv, mv)
            standalone = not any(k.startswith(VAE_PFX) for k in vkeys[:20])
            for vk in vkeys:
                if vk.startswith(_VAE_STRAY_PREFIXES):
                    continue                     # training leftovers (loss/discriminator), not VAE weights
                t = hget(hv, mv, vk).float()
                if use_half:
                    t = t.half()
                sd_k = vk
                if standalone:
                    for src, dst in VAE_MAP:
                        if vk.startswith(src):
                            sd_k = dst + vk[len(src):]
                            break
                    else:
                        sd_k = VAE_PFX + vk
                vae_tensors[sd_k] = t
            gc.collect()
            log_cb(f'VAE ready — {len(vae_tensors)} tensors')
            progress_cb(10)

        def _shapes(path_, m_str, handle):
            if m_str == 'handle':
                hdr = sf_header(path_)
                return {k: hdr[k]['shape'] for k in hdr if k != '__metadata__'}
            out = {}
            for k, v in handle.items():
                try:
                    out[k] = list(v.shape)
                except AttributeError:
                    pass
            return out

        sa = _shapes(pa, ma, fa)
        sb = _shapes(pb, mb, fb)

        def _nonfloat_dtypes(path_, m_str, handle):
            out = {}
            if m_str == 'handle':
                try:
                    hdr = sf_header(path_)
                    for k, v in hdr.items():
                        if k == '__metadata__':
                            continue
                        dt = v.get('dtype', 'F32')
                        if dt in NONFLOAT_DTYPES:
                            out[k] = dt
                except Exception:
                    pass
            elif handle is not None:
                try:
                    for k, v in handle.items():
                        try:
                            if not torch.is_floating_point(v):
                                out[k] = TORCH2ST.get(v.dtype, 'I64')
                        except AttributeError:
                            pass
                except Exception:
                    pass
            return out

        nf_a = _nonfloat_dtypes(pa, ma, fa)
        nf_b = _nonfloat_dtypes(pb, mb, fb)

        vae_extra = [k for k in vae_tensors if k not in ka and k not in kb]
        write_keys = all_keys + vae_extra

        if preserve_norm_opt:
            if mode in PRESERVE_NORM_MODES:
                log_cb('  Preserve weight strength: ON — blended matrices are rescaled to the blend of the sources\' magnitudes')
            else:
                log_cb(f'  Preserve weight strength is not used by {MODE_NAMES.get(mode, "this method")} — ignored')
        advice = fp16_vae_advice(arch_a if arch_a != 'unknown' else arch_b, use_half, vae_path)
        if advice:
            log_cb(advice)
        if layer_rules:
            log_layer_rule_report(layer_rules, ka & kb, log_cb, 'both models')
            if mode in RATIO_MODES:
                log_cb('  Note: for this method a layer rule sets the strength to  α × multiplier  for the tensors '
                       'it matches (it replaces any per-block α ratio there).'
                       + ('  β is scaled by the same multiplier, so  0  keeps Model A.' if mode in (4, 5) else ''))

        mode_name = MODE_NAMES.get(mode, 'Weighted Sum')
        meta = {
            'creator': 'Model Breeder (Gradio Edition)',
            'tool': 'Checkpoint x Checkpoint Merger',
            'merge_mode': mode_name,
            'merged_checkpoints': ' + '.join(p.name for p in (pa, pb, pc) if p),
            'checkpoint_a': pa.name, 'checkpoint_b': pb.name,
            'checkpoint_c': (pc.name if pc else 'none'),
            'block_weights_json': json.dumps([round(w, 4) for w in bw_vec]),
            'alpha': f'{alpha:.4f}',
            'vae_baked': (Path(vae_path).name if vae_path else 'none'),
            'base_pred_type': base_pred, 'merge_pred_type': merge_pred,
            'output_precision': out_dtype_str,
            'created_at': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        }
        if layer_rules:
            meta['layer_rules_json'] = json.dumps(layer_rules)
        if preserve_norm_opt and mode in PRESERVE_NORM_MODES:
            meta['preserve_norm'] = 'true'
        if mode in (4, 5):
            meta['beta'] = f'{beta:.4f}'
            meta['alpha_ratio_json'] = json.dumps([round(w, 4) for w in alpha_ratio_vec])
            meta['beta_ratio_json'] = json.dumps([round(w, 4) for w in beta_ratio_vec])
        elif mode == 8:
            meta['ties_trim'] = f'{beta:.4f}'
            meta['alpha_ratio_json'] = json.dumps([round(w, 4) for w in alpha_ratio_vec])
        elif mode in (6, 7):
            meta['dare_droprate'] = f'{beta:.4f}'
            meta['dare_seed'] = str(dare_seed)
            meta['alpha_ratio_json'] = json.dumps([round(w, 4) for w in alpha_ratio_vec])
            if mode == 7:
                meta['clipxor_note'] = 'best-effort reconstruction of CLIP-aware text-encoder masking'

        offset = 0
        hdr_dict = {'__metadata__': meta}
        for k in write_keys:
            if k in vae_tensors:
                shape = list(vae_tensors[k].shape)
            else:
                shape = sa.get(k, []) if k in ka else sb.get(k, [])
            if k in vae_tensors:
                key_dtype = out_dtype_str
            elif k in ka:
                key_dtype = nf_a.get(k, out_dtype_str)
            else:
                key_dtype = nf_b.get(k, out_dtype_str)
            nbytes = _nbytes(key_dtype, shape)
            hdr_dict[k] = {'dtype': key_dtype, 'shape': shape, 'data_offsets': [offset, offset + nbytes]}
            offset += nbytes
        hdr_json = json.dumps(hdr_dict, separators=(',', ':')).encode('utf-8')
        pad = (8 - len(hdr_json) % 8) % 8
        hdr_bytes = hdr_json + b' ' * pad
        progress_cb(12)
        log_cb(f'Streaming merge -> {out_path.name}')
        n_wk = len(write_keys)

        with open(str(tmp_out), 'wb') as _raw_fout:
            fout = _DurableWriter(_raw_fout)
            fout.write(struct.pack('<Q', len(hdr_bytes)))
            fout.write(hdr_bytes)
            for i, k in enumerate(write_keys):
                if cancel_token is not None:
                    cancel_token.check()
                if k in vae_tensors:
                    t = vae_tensors[k]
                    if ma == 'dict' and k in fa:
                        del fa[k]
                    if mb == 'dict' and k in fb:
                        del fb[k]
                else:
                    ia, ib = k in ka, k in kb
                    cat = layout.category(k) if layout else block_cat(k)[0]
                    cs = stats.setdefault(cat, {'n': 0, 'skip': 0, 'guard': 0, 'asum': 0.0, 'bsum': 0.0})
                    if (ia and k in nf_a) or (not ia and ib and k in nf_b):
                        cs['skip'] += 1
                        cs['n'] += 1
                        t = hget(fa if ia else fb, ma if ia else mb, k)
                    elif ia and ib:
                        ta_raw = hget(fa, ma, k)
                        tb_raw = hget(fb, mb, k)
                        if not (torch.is_floating_point(ta_raw) and torch.is_floating_point(tb_raw)
                                and ta_raw.shape == tb_raw.shape):
                            cs['skip'] += 1
                            cs['n'] += 1
                            mismatched.append(k)
                            t = ta_raw
                            if torch.is_floating_point(t):
                                t = t.half() if use_half else t.float()
                        else:
                            bi = layout.slot(k) if layout else blk_idx(k)
                            if mode in RATIO_MODES:
                                if 0 <= bi < 20:
                                    eff, eff_b = alpha_ratio_vec[bi], beta_ratio_vec[bi]
                                elif cat == 'vae':
                                    eff, eff_b = 0.0, 0.0
                                else:
                                    eff = alpha_ratio_vec[0] if alpha_ratio_vec else alpha
                                    eff_b = beta_ratio_vec[0] if beta_ratio_vec else beta
                            else:
                                if 0 <= bi < 20:
                                    bw = bw_vec[bi]
                                elif cat == 'vae':
                                    bw = 0.0
                                else:
                                    bw = 1.0
                                eff = alpha * bw
                            layer_mult = layer_multiplier(k, layer_rules)
                            if layer_mult is not None:
                                eff = alpha * layer_mult
                                if mode in (4, 5):
                                    # Sum Twice / Triple Sum also pull Model C in through β. Scale it by the
                                    # same multiplier so that "0" really keeps Model A and "1" is the normal
                                    # merge. (DARE's β is a drop *rate*, not a strength — never scaled.)
                                    eff_b = beta * layer_mult
                            cs['n'] += 1
                            if (mode in (1, 4, 5) or (mode == 8 and fc is not None)) and not (fc and k in kc):
                                c_missing.append(k)
                            cs['asum'] += eff
                            if mode in RATIO_MODES:
                                cs['bsum'] += eff_b
                            ta, tb = ta_raw.float(), tb_raw.float()
                            if torch.isnan(ta).any() or torch.isinf(ta).any():
                                ta = torch.nan_to_num(ta, nan=0., posinf=clip_max, neginf=-clip_max).clamp(-clip_max, clip_max)
                            if torch.isnan(tb).any() or torch.isinf(tb).any():
                                tb = torch.nan_to_num(tb, nan=0., posinf=clip_max, neginf=-clip_max).clamp(-clip_max, clip_max)
                            np_parts = None              # (weight, source-norm) pairs for preserve-norm
                            if mode == 0:
                                t = ta * (1.0 - eff) + tb * eff
                                if preserve_norm_opt:
                                    np_parts = [(1.0 - eff, ta), (eff, tb)]
                            elif mode == 1:
                                if fc and k in kc:
                                    tc = hget(fc, mc, k).float()
                                    t = ta + (tb - tc) * eff
                                    del tc
                                else:
                                    t = ta * (1.0 - eff) + tb * eff
                            elif mode == 2:
                                if eff == 0.0:
                                    t = ta
                                else:
                                    s = 1. / (1. + math.exp(max(-50.0, min(50.0, -12. * (eff - .5)))))
                                    t = ta * (1.0 - s) + tb * s
                                    if preserve_norm_opt:
                                        np_parts = [(1.0 - s, ta), (s, tb)]
                            elif mode == 3:
                                if eff == 0.0:
                                    t = ta
                                elif eff == 1.0:
                                    t = tb
                                else:
                                    v0, v1 = ta.reshape(-1), tb.reshape(-1)
                                    n0, n1 = torch.linalg.vector_norm(v0), torch.linalg.vector_norm(v1)
                                    if n0 < 1e-8 or n1 < 1e-8:
                                        t = ta * (1.0 - eff) + tb * eff
                                    else:
                                        dot = torch.clamp(torch.dot(v0, v1) / (n0 * n1), -1.0, 1.0)
                                        if torch.abs(dot) > 0.9995:
                                            t = ta * (1.0 - eff) + tb * eff
                                        else:
                                            omega = torch.acos(dot)
                                            so = torch.sin(omega)
                                            s0 = torch.sin((1.0 - eff) * omega) / so
                                            s1 = torch.sin(eff * omega) / so
                                            t = (s0 * v0 + s1 * v1).reshape(ta.shape)
                                            del so, omega, s0, s1, dot
                                    del v0, v1, n0, n1
                            elif mode == 4:
                                step1 = ta * (1.0 - eff) + tb * eff
                                if fc and k in kc:
                                    tc = hget(fc, mc, k).float()
                                    t = step1 * (1.0 - eff_b) + tc * eff_b
                                    if preserve_norm_opt:
                                        np_parts = [((1.0 - eff) * (1.0 - eff_b), ta), (eff * (1.0 - eff_b), tb), (eff_b, tc)]
                                    del tc
                                else:
                                    t = step1
                                    if preserve_norm_opt:
                                        np_parts = [(1.0 - eff, ta), (eff, tb)]
                                del step1
                            elif mode == 5:
                                if fc and k in kc:
                                    tc = hget(fc, mc, k).float()
                                    wA = 1.0 - (eff + eff_b)
                                    t = ta * wA + tb * eff + tc * eff_b
                                    if preserve_norm_opt:
                                        np_parts = [(wA, ta), (eff, tb), (eff_b, tc)]
                                    del tc
                                else:
                                    t = ta * (1.0 - eff) + tb * eff
                                    if preserve_norm_opt:
                                        np_parts = [(1.0 - eff, ta), (eff, tb)]
                            elif mode == 8:
                                tc8 = hget(fc, mc, k).float() if (fc and k in kc) else None
                                t = ties_merge(ta, tb, tc8, eff, eff_b)
                                del tc8
                            elif mode == 6:
                                t = dare_delta(ta, tb, eff, eff_b, dare_seed, k, clip_max, use_magnitude_mask=False)
                            else:
                                t = dare_delta(ta, tb, eff, eff_b, dare_seed, k, clip_max, use_magnitude_mask=(cat == 'text'))
                            if np_parts is not None:
                                t, f_np = preserve_norm(t, [(w, float(torch.linalg.vector_norm(x))) for w, x in np_parts])
                                if f_np > 1.0:
                                    cs['npres'] = cs.get('npres', 0) + 1
                                np_parts = None            # drop the references so the big tensors can be freed
                            if torch.isnan(t).any() or torch.isinf(t).any():
                                t = ta.clamp(-clip_max, clip_max)
                                cs['guard'] += 1
                            else:
                                t = t.clamp(-clip_max, clip_max)
                            del ta, tb
                            t = t.half() if use_half else t
                    else:
                        cs['skip'] += 1
                        cs['n'] += 1
                        t = hget(fa if ia else fb, ma if ia else mb, k)
                        if torch.is_floating_point(t):
                            t = t.half() if use_half else t.float()
                    if ma == 'dict' and k in fa:
                        del fa[k]
                    if mb == 'dict' and k in fb:
                        del fb[k]
                    if mc == 'dict' and fc and k in fc:
                        del fc[k]
                t = nan_safe(t, use_half)
                if out_dtype_str == 'BF16' and torch.is_floating_point(t):
                    t = t.to(torch.bfloat16)
                nbytes = t.numel() * t.element_size()
                fout.write(_tensor_bytes(t))
                del t
                if i % 40 == 0 or nbytes > 64 * 1024 * 1024:
                    gc.collect()
                    progress_cb(int(12 + (i + 1) / n_wk * 76))
            fout.final_sync()
        del fa, fb, fc, vae_tensors
        gc.collect()
        if mismatched:
            log_cb(f'⚠ {len(mismatched)} tensor(s) exist in both models with a different shape or type and were copied '
                   f'from Model A unchanged (e.g. {", ".join(mismatched[:3])}). Different model types (for example an '
                   f'inpainting model and a normal one) cannot be blended there.')
        if c_missing:
            log_cb(f'⚠ {len(c_missing)} tensor(s) are not in Model C, so they were merged with a plain weighted sum of '
                   f'A and B instead of this method (e.g. {", ".join(c_missing[:3])}).')
        progress_cb(98)
        log_cb('Post-flight scan...')
        postflight_scan(tmp_out, log_cb)
        guards.replace_with_retry(tmp_out, out_path)   # only now does the real file change
        progress_cb(100)
        log_cb(f'✓ Merge complete: {out_path.name}')
        active = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                  for k, v in stats.items()}
        log_cb('Per-category summary: ' + json.dumps(active))
        return stats
    except BaseException:
        guards.unlink_quiet(tmp_out)
        raise
    finally:
        for h in open_handles:
            _close_handle(h)
        gc.collect()


# ─────────────────────────────────────────────────────────────────────────
# Checkpoint + LoRA baking  (standard LoRA / LoKr / LoHA; safetensors only)
# ─────────────────────────────────────────────────────────────────────────
_RESNET_RENAMES = {'_conv1': '_in_layers_2', '_conv2': '_out_layers_3',
                   '_time_emb_proj': '_emb_layers_1', '_conv_shortcut': '_skip_connection'}


def _diffusers_unet_map(is_xl: bool) -> dict:
    """diffusers UNet block names -> original (LDM / SGM) block names, as used in single-file checkpoints.
    Generated from the real layouts instead of hand-typed (the old hand-typed SD1.5 table was off by
    one in the decoder, so every up-block attention LoRA module was silently skipped).

      SD1.5: 4 down blocks (attention in 0,1,2), 4 up blocks (attention in 1,2,3)
      SDXL : 3 down blocks (attention in 1,2),   3 up blocks (attention in 0,1)
    Each block holds 2 down / 3 up layers; the original numbering is a running index over all layers."""
    m = {}
    n_blocks = 3 if is_xl else 4
    attn_down = (1, 2) if is_xl else (0, 1, 2)
    attn_up = (0, 1) if is_xl else (1, 2, 3)
    for d in range(n_blocks):
        for r in range(2):
            m[f'down_blocks_{d}_resnets_{r}'] = f'input_blocks_{3 * d + r + 1}_0'
            if d in attn_down:
                m[f'down_blocks_{d}_attentions_{r}'] = f'input_blocks_{3 * d + r + 1}_1'
        if d < n_blocks - 1:
            m[f'down_blocks_{d}_downsamplers_0_conv'] = f'input_blocks_{3 * d + 3}_0_op'
    m['mid_block_resnets_0'] = 'middle_block_0'
    m['mid_block_attentions_0'] = 'middle_block_1'
    m['mid_block_0_attentions_0'] = 'middle_block_1'          # alternate spelling seen in some exports
    m['mid_block_resnets_1'] = 'middle_block_2'
    for u in range(n_blocks):
        for r in range(3):
            m[f'up_blocks_{u}_resnets_{r}'] = f'output_blocks_{3 * u + r}_0'
            if u in attn_up:
                m[f'up_blocks_{u}_attentions_{r}'] = f'output_blocks_{3 * u + r}_1'
        if u < n_blocks - 1:
            m[f'up_blocks_{u}_upsamplers_0_conv'] = f'output_blocks_{3 * u + 2}_{2 if u in attn_up else 1}_conv'
    return m


def _to_ldm_name(suffix: str, d2c: dict):
    """Convert a diffusers-style underscore name (after the lora_unet_ prefix) to the original
    layout, or None if it doesn't start with a known diffusers block."""
    for d, c in d2c.items():
        if suffix == d or suffix.startswith(d + '_'):
            rest = suffix[len(d):]
            if '_resnets_' in d:
                rest = _RESNET_RENAMES.get(rest, rest)
            return c + rest
    return None


def is_te_key(k: str) -> bool:
    return any(x in k for x in ('conditioner', 'cond_stage_model', 'text_encoder'))


_LORA_SUFFIXES = (
    ('.lora_down.weight', 'down'), ('.lora_up.weight', 'up'),
    # PEFT / diffusers / ai-toolkit naming and the dotted "lora.down" style some trainers write (v2.6)
    ('.lora_A.weight', 'down'), ('.lora_B.weight', 'up'), ('.lora_A.default.weight', 'down'), ('.lora_B.default.weight', 'up'),
    ('.lora.down.weight', 'down'), ('.lora.up.weight', 'up'), ('_lora_down_weight', 'down'),
    ('_lora_up_weight', 'up'), ('.alpha', 'alpha'), ('_alpha', 'alpha'),
    ('.lokr_w1', 'lokr_w1'), ('.lokr_w1_a', 'lokr_w1_a'), ('.lokr_w1_b', 'lokr_w1_b'),
    ('.lokr_w2', 'lokr_w2'), ('.lokr_w2_a', 'lokr_w2_a'), ('.lokr_w2_b', 'lokr_w2_b'), ('.lokr_t2', 'lokr_t2'),
    ('.hada_w1_a', 'hada_w1_a'), ('.hada_w1_b', 'hada_w1_b'), ('.hada_w2_a', 'hada_w2_a'),
    ('.hada_w2_b', 'hada_w2_b'), ('.hada_t1', 'hada_t1'), ('.hada_t2', 'hada_t2'),
)


def _collect_lora_modules(h):
    """Group the tensors of one open LoRA/LoKr/LoHA file by module: ({module_base: {part: key}}, {dora modules}).
    Shared by the baker and the analysers so they can never disagree about what a file contains."""
    pairs, dora = {}, set()
    for k in h.keys():
        if k.endswith('.dora_scale'):
            dora.add(k[:-len('.dora_scale')])
            continue
        if k.endswith('_dora_scale'):
            dora.add(k[:-len('_dora_scale')])
            continue
        for suf, part in _LORA_SUFFIXES:
            if k.endswith(suf):
                if suf == '_alpha' and k.endswith('.alpha'):
                    continue
                pairs.setdefault(k[:-len(suf)], {})[part] = k
                break
    return pairs, dora


def lora_module_delta(lh, info: dict, shape, log_cb=None, name: str = ''):
    """The weight change one LoRA / LoKr / LoHA module makes to a tensor of `shape`, as (raw, scale): the baked
    result is  W + raw * strength * scale.  `raw` already has the target's shape. Returns None when the module's
    shape does not fit the target (it is then left out, exactly as the baker always did).
    This is the single implementation used for baking AND for every analysis, so they always agree."""
    if 'down' in info and 'up' in info:
        dn = lh.get_tensor(info['down']).float()
        up = lh.get_tensor(info['up']).float()
        dim = dn.shape[0]
        sc = lh.get_tensor(info['alpha']).item() / dim if 'alpha' in info else 1.0
        raw = (up.flatten(1)) @ (dn.flatten(1))
        raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        del dn, up
        n = 1
        for d in shape:
            n *= int(d)
        return (raw.reshape(shape), sc) if raw.numel() == n else None
    if 'lokr_w1' in info or 'lokr_w1_a' in info:
        # Scale follows the reference (LyCORIS / ComfyUI) behaviour: alpha/rank when a factor is low-rank
        # decomposed, else 1.0. (Using the raw alpha multiplied the delta by alpha — often 16-128x.)
        lokr_dim = None
        if 'lokr_w1_a' in info:
            w1a_ = lh.get_tensor(info['lokr_w1_a']).float()
            w1b_ = lh.get_tensor(info['lokr_w1_b']).float()
            lokr_dim = w1b_.shape[0]
            w1 = w1a_ @ w1b_
            del w1a_, w1b_
        else:
            w1 = lh.get_tensor(info['lokr_w1']).float()
        if 'lokr_w2_a' in info:
            w2a_ = lh.get_tensor(info['lokr_w2_a']).float()
            w2b_ = lh.get_tensor(info['lokr_w2_b']).float()
            lokr_dim = w2b_.shape[0]
            if 'lokr_t2' in info:
                t2_ = lh.get_tensor(info['lokr_t2']).float()
                w2 = torch.einsum('i j k l,i r,j s->r s k l', t2_, w2a_, w2b_)
                del t2_
            else:
                w2 = w2a_ @ w2b_
            del w2a_, w2b_
        else:
            w2 = lh.get_tensor(info['lokr_w2']).float()
        if w2.dim() == 4:
            w1 = w1.unsqueeze(2).unsqueeze(3)
        raw = torch.kron(w1, w2)
        raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        r2 = raw.flatten(1) if raw.dim() > 2 else raw
        rows = int(shape[0])
        cols = 1
        for d in shape[1:]:
            cols *= int(d)
        if tuple(r2.shape) != (rows, cols):
            if log_cb:
                log_cb(f'  ⚠ LoKr shape mismatch on {name}: {tuple(r2.shape)} vs {(rows, cols)} — skipped')
            return None
        sc = lh.get_tensor(info['alpha']).item() / lokr_dim if ('alpha' in info and lokr_dim) else 1.0
        return r2.reshape(shape), sc
    if 'hada_w1_a' in info:
        w1a = lh.get_tensor(info['hada_w1_a']).float()
        w1b = lh.get_tensor(info['hada_w1_b']).float()
        w2a = lh.get_tensor(info['hada_w2_a']).float()
        w2b = lh.get_tensor(info['hada_w2_b']).float()
        if 'hada_t1' in info:
            t1_ = lh.get_tensor(info['hada_t1']).float()
            t2_ = lh.get_tensor(info['hada_t2']).float()
            m1 = torch.einsum('i j k l,i r,j s->r s k l', t1_, w1a, w1b)
            m2 = torch.einsum('i j k l,i r,j s->r s k l', t2_, w2a, w2b)
        else:
            m1, m2 = w1a @ w1b, w2a @ w2b
        raw = m1 * m2
        raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        sc = lh.get_tensor(info['alpha']).item() / w1b.shape[0] if 'alpha' in info else 1.0
        del w1a, w1b, w2a, w2b, m1, m2
        n = 1
        for d in shape:
            n *= int(d)
        return (raw.reshape(shape), sc) if raw.numel() == n else None
    return None



def _make_lora_resolver(ck_keys):
    """-> (resolve, is_xl). resolve(module_base) gives the checkpoint tensor key a LoRA module targets, or None.
    Handles kohya (lora_unet_...), diffusers/PEFT (unet./text_encoder.) naming for SD1.5 and SDXL."""
    PFXS_XL = [('lora_unet_', 'model_diffusion_model_'), ('lora_te1_', 'conditioner_embedders_0_transformer_'),
               ('lora_te2_', 'conditioner_embedders_1_model_transformer_'), ('lora_te_', 'cond_stage_model_transformer_'),
               ('lora_text_encoder_', 'cond_stage_model_transformer_'), ('unet.', 'model_diffusion_model_'),
               ('text_encoder_2.', 'conditioner_embedders_1_model_transformer_'), ('text_encoder.', 'conditioner_embedders_0_transformer_')]
    PFXS_15 = [('lora_unet_', 'model_diffusion_model_'), ('lora_te_', 'cond_stage_model_transformer_'),
               ('lora_text_encoder_', 'cond_stage_model_transformer_'), ('unet.', 'model_diffusion_model_'),
               ('text_encoder.', 'cond_stage_model_transformer_')]

    is_xl = any('conditioner' in k for k in ck_keys[:50])
    PFXS = PFXS_XL if is_xl else PFXS_15
    D2C = _diffusers_unet_map(is_xl)
    lu = {k[:-7].replace('.', '_'): k for k in ck_keys if k.endswith('.weight') or k.endswith('_weight')}

    def _res(b):
        bn = b.replace('.', '_').replace('__', '_').replace('_processor_', '_')
        bl = bn.lower()
        for lp_, sp_ in PFXS:
            lp_n = lp_.replace('.', '_')
            if bl.startswith(lp_n):
                suf = bn[len(lp_n):]
                m = lu.get(sp_ + suf)
                if m:
                    return m
                conv = _to_ldm_name(suf, D2C)
                if conv:
                    m = lu.get(sp_ + conv)
                    if m:
                        return m
                return None
        return None
    return _res, is_xl


def _bake_lora_dit(stack, dinfo, base_p, loras_wts, bw_vec, out_p, fp16, progress_cb, log_cb,
                   unet_w, meta_extra, cancel_token, layer_rules, out_dtype=None):
    """Bake LoRA / LoKr / LoHA files into a Krea 2, Z-Image or Anima checkpoint (v2.6).

    Same streaming contract as the SDXL baker (one tensor in memory at a time, atomic output, post-flight scan) but with its own
    name matching (dit.LoraResolver): the file is treated as a plain transformer, there is no text encoder inside it, and the
    result is written in bfloat16 (the models' native precision) unless told otherwise. A LoRA that matches nothing is an error,
    never a silent no-op."""
    base_p, out_p = Path(base_p), Path(out_p)
    tmp_out = guards.partial_path(out_p)
    why = dit.scaled_fp8_problem(dit.read_header(base_p))
    if why:
        raise ValueError(f'{base_p.name}: {why}')
    out_dtype = out_dtype or 'BF16'
    use_half = out_dtype == 'F16'
    guards.require_ram(768, f'a {dinfo.label} LoRA bake')
    guards.check_disk_space(out_p.parent, guards.estimate_output_bytes(base_p, fp16=(out_dtype != 'F32')), 'the baked checkpoint')
    guards.sanity_check_block_weights(bw_vec, log_cb)
    loras_wts = [tuple(e) + (None,) * (3 - len(e)) for e in loras_wts]
    guards.require_finite([e[1] for e in loras_wts], 'LoRA weights')
    guards.require_finite([unet_w], 'model multiplier')
    for e in loras_wts:
        if e[2] is not None:
            if len(e[2]) != 20:
                raise ValueError('Per-LoRA block multipliers need exactly 20 values.')
            guards.require_finite(list(e[2]), 'per-LoRA block multipliers')

    bhdr = {k: v for k, v in sf_header(base_p).items() if k != '__metadata__'}
    ck_keys = list(bhdr)
    layout = dit.Layout(ck_keys)
    resolver = dit.LoraResolver(ck_keys, {k: tuple(v['shape']) for k, v in bhdr.items()})
    log_cb(f'Base: {base_p.name}  ·  {dinfo.label} ({dinfo.layout} naming, {layout.n_main} main blocks)')
    meta_name = f'{base_p.name} {(sf_metadata_text(base_p))}'.lower()
    if any(w in meta_name for w in ('turbo', 'distill', 'lightning', 'schnell')):
        log_cb('ℹ This looks like a distilled (Turbo) model. Distillation is fragile: keep each LoRA strength low (about 0.3–0.6), '
               'test with the model\'s own steps and CFG, and raise strengths one at a time.')
    progress_cb(4)

    ops = {k: [] for k in ck_keys}            # checkpoint key -> [(handle, info, plan, target, effective strength)]
    n_applied = 0
    for li, (lp, lw, lmult) in enumerate(loras_wts):
        lp = Path(lp)
        log_cb(f'  LoRA {lp.name}  weight={lw:+.3f}' + ('  (+ per-block multipliers)' if lmult is not None else ''))
        h = stack.enter_context(safe_open(str(lp), framework='pt', device='cpu'))
        pairs, dora = _collect_lora_modules(h)
        if not pairs:
            raise ValueError(f'{lp.name} has no LoRA / LoKr / LoHA weights.')
        matched = unmatched = te = dora_skipped = no_alpha = 0
        examples = []
        for base, info in pairs.items():
            if base in dora:
                dora_skipped += 1
                continue
            if base.startswith(('text_encoder', 'lora_te', 'lora_text_encoder', 'te.')):
                te += 1
                continue
            plan = resolver.resolve(base)
            if plan is None:
                unmatched += 1
                if len(examples) < 3:
                    examples.append(base)
                continue
            if 'down' in info and 'alpha' not in info:
                no_alpha += 1
            matched += 1
            for tg in plan.targets:
                bi = layout.slot(tg.key)
                bw = bw_vec[bi] if 0 <= bi < 20 else 1.0
                lm = layer_multiplier(tg.key, layer_rules)
                if lm is not None:
                    bw = lm
                if bw == 0.0:
                    continue
                dk = lmult[bi] if (lmult is not None and 0 <= bi < 20) else 1.0
                ops[tg.key].append((h, info, plan, tg, lw * bw * unet_w * dk))
        n_applied += matched
        total = matched + unmatched
        if matched == 0:
            hint = ''
            if any(b.startswith(('lora_unet_down_blocks', 'lora_unet_input_blocks', 'unet.down_blocks')) for b in pairs):
                hint = ' It looks like an SD1.5/SDXL LoRA.'
            raise ValueError(f'{lp.name} does not fit this {dinfo.label} checkpoint: none of its {len(pairs)} layers matched '
                             f'(e.g. {", ".join(list(pairs)[:2])}). It was probably trained for a different model.{hint}')
        log_cb(f'    matched {matched} of {total} layers' + (f' · {te} text-encoder layer(s) ignored (not part of this file)' if te else ''))
        if unmatched:
            log_cb(f'⚠ {unmatched} layer(s) of {lp.name} did not match and were NOT applied (e.g. {", ".join(examples)}).'
                   + (' If this is most of the file, the LoRA is for another model.' if unmatched > matched else ''))
        if dora_skipped:
            log_cb(f'⚠ {dora_skipped} DoRA layer(s) of {lp.name} were skipped: DoRA magnitude vectors cannot be baked into a plain file.')
        if no_alpha:
            log_cb(f'  Note: {no_alpha} layer(s) carry no alpha value; strength 1.0 per rank is assumed (the usual case when alpha equals rank).')
    if layer_rules:
        log_layer_rule_report(layer_rules, [k for k, v in ops.items() if v], log_cb, 'the layers these LoRAs change')
    total_ops = sum(len(v) for v in ops.values())
    log_cb(f'Mapped {total_ops} LoRA operation(s) onto {sum(1 for v in ops.values() if v)} tensor(s)')
    if total_ops == 0:
        log_cb('⚠ Every LoRA layer was blocked by the block-weight recipe (0 everywhere they apply) — this bake will have no effect.')
    progress_cb(14)

    off = 0
    ohdr = {'__metadata__': dict(meta_extra or {})}
    keep = set()                                     # integer / bookkeeping tensors are copied unchanged
    for k in ck_keys:
        src_dt = bhdr[k].get('dtype', 'F32')
        if src_dt in NONFLOAT_DTYPES:
            keep.add(k)
        dt = src_dt if k in keep else out_dtype
        nb = _nbytes(dt, bhdr[k]['shape'])
        ohdr[k] = {'dtype': dt, 'shape': bhdr[k]['shape'], 'data_offsets': [off, off + nb]}
        off += nb
    hj = json.dumps(ohdr, separators=(',', ':')).encode('utf-8')
    hbytes = hj + b' ' * ((8 - len(hj) % 8) % 8)
    log_cb(f'Streaming bake -> {out_p.name}  (output {out_dtype})')
    n = len(ck_keys)
    moved_num = moved_den = 0.0
    try:
        with open(str(tmp_out), 'wb') as raw_out:
            fout = _DurableWriter(raw_out)
            fout.write(struct.pack('<Q', len(hbytes)))
            fout.write(hbytes)
            with safe_open(str(base_p), framework='pt', device='cpu') as bf:
                for i, k in enumerate(ck_keys):
                    if cancel_token is not None:
                        cancel_token.check()
                    t = bf.get_tensor(k)
                    if k in keep:
                        fout.write(_tensor_bytes(t))
                        continue
                    t = t.float()
                    base_norm = None
                    for lh, info, plan, tg, eff in ops[k]:
                        try:
                            got = lora_module_delta(lh, info, plan.delta_shape, log_cb, k)
                        except Exception as e:
                            log_cb(f'  ⚠ skipped one LoRA operation on {k}: {e}')
                            continue
                        if got is None:
                            log_cb(f'  ⚠ a LoRA layer did not fit the shape of {k} and was skipped')
                            continue
                        raw, sc = got
                        if tg.src is not None:
                            raw = raw[tg.src]
                        delta = raw * (eff * sc)
                        if base_norm is None:
                            base_norm = float(torch.linalg.vector_norm(t))
                        if tg.dst is None:
                            if delta.shape != t.shape:
                                log_cb(f'  ⚠ shape mismatch on {k}: skipped')
                                continue
                            t = t + delta
                        else:
                            t[tg.dst] = t[tg.dst] + delta
                        moved_num += float(torch.linalg.vector_norm(delta)) ** 2
                        del raw, delta
                    if base_norm is not None:
                        moved_den += base_norm ** 2
                    t = torch.nan_to_num(t, nan=0.0, posinf=65504.0, neginf=-65504.0).clamp(-65504.0, 65504.0)
                    t = t.half() if use_half else (t.to(torch.bfloat16) if out_dtype == 'BF16' else t)
                    fout.write(_tensor_bytes(t))
                    del t
                    if i % 40 == 0 or bhdr[k]['shape'] and math.prod(bhdr[k]['shape']) > 16_000_000:
                        gc.collect()
                        progress_cb(int(14 + (i + 1) / n * 80))
            fout.final_sync()
        gc.collect()
        progress_cb(95)
        log_cb('Post-flight scan...')
        postflight_scan(tmp_out, log_cb)
        guards.replace_with_retry(tmp_out, out_p)
        progress_cb(97)
        if moved_den > 0:
            pct = 100.0 * math.sqrt(moved_num / moved_den)
            log_cb(f'  The touched weights moved by about {pct:.1f}% in total.'
                   + (' That is a large change: if faces, hands or fine detail got worse, lower the LoRA strengths.' if pct > 25 else ''))
        log_cb(f'✓ Bake done: {out_p.name}  ({out_p.stat().st_size / 1e6:.0f} MB)')
    except BaseException:
        guards.unlink_quiet(tmp_out)
        raise


def sf_metadata_text(path) -> str:
    """Text of the safetensors metadata (used only to recognise a 'turbo' model); never raises."""
    try:
        return json.dumps(sf_header(path).get('__metadata__', {}) or {})
    except Exception:
        return ''


def bake_lora_stage(base_p, loras_wts, bw_vec, out_p, fp16, progress_cb, log_cb,
                    unet_w=1.0, te_w=1.0, meta_extra=None, cancel_token=None, layer_rules=None):
    """Bake up to N LoRA/LoKr/LoHA files into a base .safetensors checkpoint
    (streamed). Every LoRA file handle is owned by an ExitStack, so none can
    leak — even if opening the 3rd of 4 LoRAs fails — and each mapping is
    released before this returns (required on Windows to delete/rename them)."""
    with ExitStack() as stack:
        return _bake_lora_stage_impl(stack, base_p, loras_wts, bw_vec, out_p, fp16, progress_cb,
                                     log_cb, unet_w, te_w, meta_extra, cancel_token, layer_rules)


def _bake_lora_stage_impl(stack, base_p, loras_wts, bw_vec, out_p, fp16, progress_cb, log_cb,
                          unet_w=1.0, te_w=1.0, meta_extra=None, cancel_token=None, layer_rules=None):
    """loras_wts: list of (lora_path, weight). Supports standard LoRA, LoKr, LoHA.
    Base checkpoint must be .safetensors (streaming requires the safetensors
    header format; for a .ckpt base, merge it with Checkpoint x Checkpoint
    Merger's Weighted Sum first, or convert it to .safetensors)."""
    base_p, out_p = Path(base_p), Path(out_p)
    tmp_out = guards.partial_path(out_p)
    if base_p.suffix.lower() != '.safetensors':
        raise ValueError('LoRA baking requires a .safetensors base checkpoint.')

    _check_inputs(base_p, *[e[0] for e in loras_wts])
    dinfo = dit.detect_file(base_p)
    if dinfo is not None:
        return _bake_lora_dit(stack, dinfo, base_p, loras_wts, bw_vec, out_p, fp16, progress_cb, log_cb,
                              unet_w, meta_extra, cancel_token, layer_rules)
    guards.require_ram(512, 'a LoRA bake')
    guards.check_disk_space(out_p.parent, guards.estimate_output_bytes(base_p, fp16=fp16), 'the baked checkpoint')
    guards.sanity_check_block_weights(bw_vec, log_cb)
    # entries are (path, weight) or (path, weight, per-LoRA block multipliers [20] | None)
    loras_wts = [tuple(e) + (None,) * (3 - len(e)) for e in loras_wts]
    guards.require_finite([e[1] for e in loras_wts], 'LoRA weights')
    for e in loras_wts:
        if e[2] is not None:
            if len(e[2]) != 20:
                raise ValueError('Per-LoRA block multipliers need exactly 20 values.')
            guards.require_finite(list(e[2]), 'per-LoRA block multipliers')
    guards.require_finite([unet_w, te_w], 'UNet / text-encoder multipliers')

    log_cb(f'Base: {base_p.name}')
    progress_cb(4)

    def _b(k, s):
        return k[:-len(s)]

    handles, pair_maps = [], []
    for lp, lw, lmult in loras_wts:
        lp = Path(lp)
        log_cb(f'  LoRA {lp.name}  weight={lw:+.3f}' + ('  (+ per-block clash fix)' if lmult is not None else ''))
        h = stack.enter_context(safe_open(str(lp), framework='pt', device='cpu'))
        handles.append(h)
        pairs, dora = _collect_lora_modules(h)
        pair_maps.append((pairs, dora, lw, lmult))
    progress_cb(10)

    try:
        with safe_open(str(base_p), framework='pt', device='cpu') as bf:
            ck_keys = list(bf.keys())
        _res, is_xl = _make_lora_resolver(ck_keys)

        kd = {k: [] for k in ck_keys}
        skipped, skipped_examples = 0, []
        targeted = set()            # checkpoint tensors that at least one LoRA module maps onto
        for li, (pairs, dora, lw, lmult) in enumerate(pair_maps):
            for b, info in pairs.items():
                if b in dora and not any(x in info for x in ['down', 'up', 'lokr_w1', 'hada_w1_a']):
                    continue
                ck_k = _res(b)
                if ck_k is None:
                    skipped += 1
                    if len(skipped_examples) < 3:
                        skipped_examples.append(b)
                    continue
                targeted.add(ck_k)
                bi = blk_idx(ck_k)
                bw = bw_vec[bi] if 0 <= bi < 20 else 1.0
                layer_mult = layer_multiplier(ck_k, layer_rules)
                if layer_mult is not None:
                    bw = layer_mult
                if bw == 0.0:
                    continue
                te_m = te_w if is_te_key(ck_k) else unet_w
                dk = lmult[bi] if (lmult is not None and 0 <= bi < 20) else 1.0
                kd[ck_k].append((handles[li], info, lw * bw * te_m * dk))
        total_mapped = sum(len(v) for v in kd.values())
        log_cb(f'Mapped {total_mapped} LoRA op(s), skipped {skipped} unmatched module(s)')
        if layer_rules:
            log_layer_rule_report(layer_rules, targeted, log_cb, 'the layers these LoRAs change')
        if skipped:
            log_cb(f'⚠ {skipped} LoRA module(s) did not match this checkpoint and were NOT applied '
                   f'(e.g. {", ".join(skipped_examples)}). The LoRA may be for a different base model '
                   f'(SD1.5 vs SDXL), or use layer types that cannot be baked into a single file.')
        if total_mapped == 0 and any(len(p) for p, _d, _w, _m in pair_maps):
            log_cb('⚠ ALL LoRA layers were blocked by the block-weight recipe (0 everywhere '
                   'they apply) — this bake will have zero effect. Check your block weights.')
        progress_cb(15)

        bhdr = {k: v for k, v in sf_header(base_p).items() if k != '__metadata__'}

        odt = 'F16' if fp16 else 'F32'
        off = 0
        ohdr = {'__metadata__': (meta_extra or {})}
        nonfloat_keys = set()
        for k in ck_keys:
            shp = bhdr[k]['shape']
            src_dt = bhdr[k].get('dtype', 'F32')
            key_dtype = src_dt if src_dt in NONFLOAT_DTYPES else odt
            if src_dt in NONFLOAT_DTYPES:
                nonfloat_keys.add(k)
            nb = _nbytes(key_dtype, shp)
            ohdr[k] = {'dtype': key_dtype, 'shape': shp, 'data_offsets': [off, off + nb]}
            off += nb
        hj = json.dumps(ohdr, separators=(',', ':')).encode('utf-8')
        pad = (8 - len(hj) % 8) % 8
        hbytes = hj + b' ' * pad
        progress_cb(18)
        log_cb(f'Streaming bake -> {out_p.name}')

        n = len(ck_keys)
        try:
            with open(str(tmp_out), 'wb') as _raw_fout:
                fout = _DurableWriter(_raw_fout)
                fout.write(struct.pack('<Q', len(hbytes)))
                fout.write(hbytes)
                with safe_open(str(base_p), framework='pt', device='cpu') as bf:
                    for i, k in enumerate(ck_keys):
                        if cancel_token is not None:
                            cancel_token.check()
                        if k in nonfloat_keys:
                            traw = bf.get_tensor(k)
                            fout.write(traw.contiguous().numpy().tobytes())
                            del traw
                            if i % 40 == 0:
                                gc.collect()
                                progress_cb(int(18 + (i + 1) / n * 77))
                            continue
                        t = bf.get_tensor(k).float()
                        for lh, info, eff in kd[k]:
                            try:
                                got = lora_module_delta(lh, info, t.shape, log_cb, k)
                                if got is not None:
                                    raw, sc = got
                                    t = t + raw * eff * sc
                                    del raw
                            except Exception as e:
                                log_cb(f'  ⚠ skipped one LoRA op on {k}: {e}')
                        t = t.float().clamp(-65504.0, 65504.0)
                        t = torch.nan_to_num(t, nan=0.0, posinf=65504.0, neginf=-65504.0).clamp(-65504.0, 65504.0)
                        nbytes = t.numel() * (2 if fp16 else 4)
                        tout = t.half() if fp16 else t
                        fout.write(tout.contiguous().numpy().tobytes())
                        del t, tout
                        if i % 40 == 0 or nbytes > 64 * 1024 * 1024:
                            gc.collect()
                            progress_cb(int(18 + (i + 1) / n * 77))
                fout.final_sync()
            gc.collect()
            progress_cb(95)
            log_cb('Post-flight scan...')
            postflight_scan(tmp_out, log_cb)
            guards.replace_with_retry(tmp_out, out_p)
            progress_cb(97)
            log_cb(f'✓ Bake done: {out_p.name}  ({out_p.stat().st_size / 1e6:.0f} MB)'
                   + (f'  ·  {skipped} LoRA module(s) skipped' if skipped else ''))
        except BaseException:
            guards.unlink_quiet(tmp_out)
            raise
    finally:
        gc.collect()


def blend_checkpoints(pa, pb, bw_vec, out_p, fp16, progress_cb, log_cb, meta_extra=None, cancel_token=None):
    """Final blend: result[block] = A*(1-w) + B*w, streamed. Safetensors only."""
    pa, pb, out_p = Path(pa), Path(pb), Path(out_p)
    tmp_out = guards.partial_path(out_p)
    if pa.suffix.lower() != '.safetensors' or pb.suffix.lower() != '.safetensors':
        raise ValueError('Final blend requires both files to be .safetensors.')
    _check_inputs(pa, pb)
    for _p in (pa, pb):
        if dit.detect_file(_p) is not None:
            raise ValueError('Final blend only supports SD 1.5 / SDXL files. For Krea 2, Z-Image and Anima, set the '
                             'block weights in the Checkpoints tab (Weighted Sum) instead.')
    guards.require_ram(512, 'a final blend')
    guards.check_disk_space(out_p.parent, guards.estimate_output_bytes(pa, pb, fp16=fp16), 'the blended checkpoint')
    guards.sanity_check_block_weights(bw_vec, log_cb)
    log_cb(f'Final blend: {pa.name}  x  {pb.name}')
    with safe_open(str(pa), framework='pt', device='cpu') as fa:
        keys_a = list(fa.keys())
    ahdr = {k: v for k, v in sf_header(pa).items() if k != '__metadata__'}
    bhdr = {k: v for k, v in sf_header(pb).items() if k != '__metadata__'}
    keys_b = set(bhdr.keys())
    ka_set = set(keys_a)
    all_keys = sorted(ka_set | keys_b)
    odt = 'F16' if fp16 else 'F32'
    off = 0
    ohdr = {'__metadata__': (meta_extra or {})}
    nonfloat_keys = set()
    for k in all_keys:
        if k in ka_set:
            shp, src_dt = ahdr[k]['shape'], ahdr[k].get('dtype', 'F32')
        else:
            shp, src_dt = bhdr[k]['shape'], bhdr[k].get('dtype', 'F32')
        key_dtype = src_dt if src_dt in NONFLOAT_DTYPES else odt
        if src_dt in NONFLOAT_DTYPES:
            nonfloat_keys.add(k)
        nb = _nbytes(key_dtype, shp)
        ohdr[k] = {'dtype': key_dtype, 'shape': shp, 'data_offsets': [off, off + nb]}
        off += nb
    hj = json.dumps(ohdr, separators=(',', ':')).encode('utf-8')
    pad = (8 - len(hj) % 8) % 8
    hbytes = hj + b' ' * pad
    progress_cb(8)
    log_cb(f'Streaming blend -> {out_p.name}')
    n = len(all_keys)
    try:
        with open(str(tmp_out), 'wb') as _raw_fout:
            fout = _DurableWriter(_raw_fout)
            fout.write(struct.pack('<Q', len(hbytes)))
            fout.write(hbytes)
            with safe_open(str(pb), framework='pt', device='cpu') as fb, \
                    safe_open(str(pa), framework='pt', device='cpu') as fa_ref:
                for i, k in enumerate(all_keys):
                    if cancel_token is not None:
                        cancel_token.check()
                    ia, ib = k in ka_set, k in keys_b
                    if k in nonfloat_keys:
                        traw = fa_ref.get_tensor(k) if ia else fb.get_tensor(k)
                        fout.write(traw.contiguous().numpy().tobytes())
                        del traw
                        if i % 40 == 0:
                            gc.collect()
                            progress_cb(int(8 + (i + 1) / n * 89))
                        continue
                    bi = blk_idx(k)
                    w = bw_vec[bi] if 0 <= bi < 20 else 0.0
                    if ia and ib and w != 0.0:
                        ta_raw, tb_raw = fa_ref.get_tensor(k), fb.get_tensor(k)
                        if not (torch.is_floating_point(ta_raw) and torch.is_floating_point(tb_raw)
                                and ta_raw.shape == tb_raw.shape):
                            t = nan_safe(ta_raw, fp16)
                            fout.write(t.contiguous().numpy().tobytes())
                            del t, ta_raw, tb_raw
                        else:
                            ta, tb = ta_raw.float(), tb_raw.float()
                            del ta_raw, tb_raw
                            ta = torch.nan_to_num(ta, nan=0.0, posinf=65504.0, neginf=-65504.0)
                            tb = torch.nan_to_num(tb, nan=0.0, posinf=65504.0, neginf=-65504.0)
                            t = ta * (1.0 - w) + tb * w
                            del ta, tb
                            t = torch.nan_to_num(t, nan=0.0, posinf=65504.0, neginf=-65504.0).clamp(-65504.0, 65504.0)
                            tout = t.half() if fp16 else t
                            fout.write(tout.contiguous().numpy().tobytes())
                            del t, tout
                    else:
                        t = nan_safe(fa_ref.get_tensor(k) if ia else fb.get_tensor(k), fp16)
                        fout.write(t.contiguous().numpy().tobytes())
                        del t
                    if i % 40 == 0:
                        gc.collect()
                        progress_cb(int(8 + (i + 1) / n * 89))
            fout.final_sync()
        gc.collect()
        progress_cb(97)
        log_cb('Post-flight scan...')
        postflight_scan(tmp_out, log_cb)
        guards.replace_with_retry(tmp_out, out_p)
        progress_cb(100)
        log_cb(f'✓ Blend done: {out_p.name}  ({out_p.stat().st_size / 1e6:.0f} MB)')
    except BaseException:
        guards.unlink_quiet(tmp_out)
        raise


# ─────────────────────────────────────────────────────────────────────────
# VAE Baker
# ─────────────────────────────────────────────────────────────────────────
def bake_vae(ckpt_path, vae_path, out_path, fp16, replace_existing, progress_cb, log_cb, cancel_token=None):
    ckpt_path, vae_path, out_path = Path(ckpt_path), Path(vae_path), Path(out_path)
    tmp_out = guards.partial_path(out_path)
    if ckpt_path.suffix.lower() != '.safetensors':
        raise ValueError('VAE baking requires a .safetensors checkpoint.')
    _check_inputs(ckpt_path, vae_path)
    if dit.detect_file(ckpt_path) is not None:
        raise ValueError('Krea 2, Z-Image and Anima keep their VAE in a separate file (the Qwen-Image VAE), so there is '
                         'nothing to bake in. VAE baking is for SD 1.5 / SDXL checkpoints.')
    guards.require_ram(384, 'a VAE bake')
    guards.check_disk_space(out_path.parent, guards.estimate_output_bytes(ckpt_path, fp16=fp16), 'the VAE-baked checkpoint')
    log_cb(f'Opening checkpoint: {ckpt_path.name}')
    with safe_open(str(ckpt_path), framework='pt', device='cpu') as hc:
        ckpt_keys = list(hc.keys())
    progress_cb(4)
    existing_vae = [k for k in ckpt_keys if k.startswith(VAE_PFX)]
    if existing_vae and not replace_existing:
        raise ValueError(f'Checkpoint already contains a VAE ({len(existing_vae)} tensors). '
                          f'Enable "Replace existing VAE" to overwrite it.')
    if existing_vae:
        log_cb(f'⚠ Replacing existing VAE ({len(existing_vae)} tensors)')

    log_cb('Loading VAE to bake in...')
    hv, mv = load_any(vae_path, security_log=log_cb)
    if mv == 'dict':
        guards.require_ram(guards.estimate_ckpt_ram_mb(vae_path), 'loading the VAE fully into RAM')
    vkeys = hkeys(hv, mv)
    standalone = not any(k.startswith(VAE_PFX) for k in vkeys[:20])
    vae_tensors = {}
    for vk in vkeys:
        if vk.startswith(_VAE_STRAY_PREFIXES):
            continue                             # training leftovers (loss/discriminator), not VAE weights
        t = hget(hv, mv, vk)
        if not hasattr(t, 'shape') or not torch.is_floating_point(t):
            continue   # a non-float tensor would not match the F16/F32 header written below
        t = nan_safe(t, fp16)
        if standalone:
            sd_k = vk
            for src, dst in VAE_MAP:
                if vk.startswith(src):
                    sd_k = dst + vk[len(src):]
                    break
            else:
                sd_k = VAE_PFX + vk
        else:
            sd_k = vk
        vae_tensors[sd_k] = t
    if mv == 'handle':
        _close_handle(hv)
    if not vae_tensors:
        raise ValueError(f'No usable tensors found in VAE file: {vae_path.name}')
    log_cb(f'  VAE ready — {len(vae_tensors)} tensors')
    progress_cb(12)

    ckhdr = {k: v for k, v in sf_header(ckpt_path).items() if k != '__metadata__'}

    base_keys = [k for k in ckpt_keys if k not in existing_vae]
    write_keys = base_keys + list(vae_tensors.keys())
    out_dtype_str = 'F16' if fp16 else 'F32'
    offset = 0
    hdr_dict = {'__metadata__': {
        'creator': 'Model Breeder (Gradio Edition)', 'tool': 'VAE Baker',
        'base_checkpoint': ckpt_path.name, 'vae_baked': vae_path.name,
        'replaced_existing_vae': str(bool(existing_vae)), 'output_precision': out_dtype_str,
        'created_at': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')}}
    for k in write_keys:
        shape = list(vae_tensors[k].shape) if k in vae_tensors else ckhdr.get(k, {}).get('shape', [])
        if k in vae_tensors:
            key_dtype = out_dtype_str
        else:
            src_dt = ckhdr.get(k, {}).get('dtype', 'F32')
            key_dtype = src_dt if src_dt in NONFLOAT_DTYPES else out_dtype_str
        nbytes = _nbytes(key_dtype, shape)
        hdr_dict[k] = {'dtype': key_dtype, 'shape': shape, 'data_offsets': [offset, offset + nbytes]}
        offset += nbytes
    hdr_json = json.dumps(hdr_dict, separators=(',', ':')).encode('utf-8')
    pad = (8 - len(hdr_json) % 8) % 8
    hdr_bytes = hdr_json + b' ' * pad
    progress_cb(15)
    log_cb(f'Streaming -> {out_path.name}  ({len(write_keys)} tensors)')
    n_wk = len(write_keys)
    try:
        with open(str(tmp_out), 'wb') as _raw_fout, safe_open(str(ckpt_path), framework='pt', device='cpu') as hc:
            fout = _DurableWriter(_raw_fout)
            fout.write(struct.pack('<Q', len(hdr_bytes)))
            fout.write(hdr_bytes)
            for i, k in enumerate(write_keys):
                if cancel_token is not None:
                    cancel_token.check()
                if k in vae_tensors:
                    t = vae_tensors[k]
                else:
                    t = nan_safe(hc.get_tensor(k), fp16)
                fout.write(t.contiguous().numpy().tobytes())
                del t
                if i % 40 == 0:
                    gc.collect()
                    progress_cb(int(15 + (i + 1) / n_wk * 78))
            fout.final_sync()
        del vae_tensors
        gc.collect()
        progress_cb(96)
        log_cb('Post-flight scan...')
        postflight_scan(tmp_out, log_cb)
        guards.replace_with_retry(tmp_out, out_path)
        progress_cb(100)
        log_cb('✓ VAE baked successfully')
    except BaseException:
        guards.unlink_quiet(tmp_out)
        raise


# ─────────────────────────────────────────────────────────────────────────
# Metadata Reader (read-only)
# ─────────────────────────────────────────────────────────────────────────
def read_metadata(path) -> dict:
    path = Path(path)
    if path.suffix.lower() != '.safetensors':
        return {'error': 'Metadata inspection only works on .safetensors files.'}
    try:
        hdr = sf_header(path)
    except Exception as e:
        return {'error': f'Could not read this file as safetensors: {e}'}
    return hdr.get('__metadata__', {}) or {}


# ─────────────────────────────────────────────────────────────────────────
# Quality tools: FP16-VAE advice, A-vs-B difference map, post-merge health report, recipe reuse
# ─────────────────────────────────────────────────────────────────────────
def fp16_vae_advice(arch: str, fp16: bool, vae_path) -> Optional[str]:
    """The original SDXL VAE overflows in half precision (black or NaN images). Warn when an SDXL result is
    saved as FP16 without choosing a VAE to bake in. A heuristic on the architecture, not a weight test."""
    if arch == 'sdxl' and fp16 and not vae_path:
        return ('⚠ SDXL + FP16 + no VAE chosen: the original SDXL VAE can produce black or NaN images in half '
                'precision. Bake in an FP16-safe SDXL VAE (e.g. "sdxl-vae-fp16-fix") with "Bake in a VAE", '
                'or save as FP32.')
    return None


def _block_names() -> list:
    return list(BLOCK_NAMES)


def _float_pair(fa, ma, fb, mb, k, sa, sb):
    """(ta, tb) as float32 when both are same-shape floating tensors, else None."""
    if sa.get(k) != sb.get(k):
        return None
    ta, tb = hget(fa, ma, k), hget(fb, mb, k)
    if not (torch.is_floating_point(ta) and torch.is_floating_point(tb)) or ta.shape != tb.shape or ta.ndim < 1:
        return None
    return ta.float(), tb.float()


def _shape_map(path_, mode_str, handle) -> dict:
    out = {}
    if mode_str == 'handle':
        hdr = sf_header(path_)
        for k, v in hdr.items():
            if k != '__metadata__':
                out[k] = list(v['shape'])
    else:
        for k, v in handle.items():
            try:
                out[k] = list(v.shape)
            except AttributeError:
                pass
    return out


def analyze_difference(pa, pb, progress_cb, log_cb, cancel_token=None) -> dict:
    """How different are A and B, block by block? Streams tensor pairs (one at a time, nothing is kept) and
    accumulates, per block index 0-19: relative change  ||B-A|| / ||A||  and cosine similarity of the weights.
    Returns {'blocks': [{'name','rel','cos','tensors'} or None x20], 'compared', 'skipped'}."""
    guards.require_ram(512, 'comparing two checkpoints')
    pa, pb = Path(pa), Path(pb)
    handles = []
    try:
        fa, ma = load_any(pa, security_log=log_cb)
        if ma == 'handle':
            handles.append(fa)
        fb, mb = load_any(pb, security_log=log_cb)
        if mb == 'handle':
            handles.append(fb)
        sa, sb = _shape_map(pa, ma, fa), _shape_map(pb, mb, fb)
        keys = sorted(set(sa) & set(sb))
        slot_of, slot_names = _slot_ctx(keys)
        acc = [None] * 20
        compared = skipped = 0
        for i, k in enumerate(keys):
            if cancel_token is not None:
                cancel_token.check()
            bi = slot_of(k)
            if not 0 <= bi < 20:
                continue
            pair = _float_pair(fa, ma, fb, mb, k, sa, sb)
            if pair is None:
                skipped += 1
                continue
            ta, tb = pair
            ta = torch.nan_to_num(ta, nan=0.0, posinf=0.0, neginf=0.0)
            tb = torch.nan_to_num(tb, nan=0.0, posinf=0.0, neginf=0.0)
            a2, b2 = float(ta.pow(2).sum()), float(tb.pow(2).sum())
            d2 = float((tb - ta).pow(2).sum())
            dot = float((ta * tb).sum())
            row = acc[bi] or {'a2': 0.0, 'b2': 0.0, 'd2': 0.0, 'dot': 0.0, 'n': 0}
            row['a2'] += a2; row['b2'] += b2; row['d2'] += d2; row['dot'] += dot; row['n'] += 1
            acc[bi] = row
            compared += 1
            del ta, tb
            if i % 25 == 0:
                progress_cb(int(5 + i / max(1, len(keys)) * 90))
                gc.collect()
        blocks = []
        for name, row in zip(slot_names, acc):
            if not row or row['a2'] <= 0 or row['b2'] <= 0:
                blocks.append(None)
                continue
            blocks.append({'name': name, 'tensors': row['n'],
                           'rel': math.sqrt(row['d2'] / row['a2']),
                           'cos': max(-1.0, min(1.0, row['dot'] / math.sqrt(row['a2'] * row['b2'])))})
        progress_cb(100)
        log_cb(f'✓ Compared {compared} tensors ({skipped} skipped: shape/type differs)')
        return {'blocks': blocks, 'compared': compared, 'skipped': skipped}
    finally:
        for h in handles:
            _close_handle(h)
        gc.collect()


def suggest_block_weights(blocks, strength: float = 0.6, floor: float = 0.25) -> list:
    """Starting-point block weights from an `analyze_difference` result: blocks where the two models agree keep
    the full merge strength (1.0); blocks where they conflict most are pulled toward Model A, down to
    1 - strength (never below `floor`). Conflict = mean of the min-max-normalised relative change and (1 - cosine).
    Blocks with no data (e.g. SD1.5 has no IN09-IN11) stay at 1.0. A heuristic to start from, not an oracle."""
    strength = max(0.0, min(1.0, float(strength)))
    have = [(i, b) for i, b in enumerate(blocks) if b]
    out = [1.0] * 20
    if len(have) < 2:
        return out

    def norm(vals):
        lo, hi = min(vals), max(vals)
        return [0.0 if hi - lo < 1e-9 else (v - lo) / (hi - lo) for v in vals]
    rel = norm([b['rel'] for _, b in have])
    dis = norm([1.0 - b['cos'] for _, b in have])
    for (i, _b), r, d in zip(have, rel, dis):
        out[i] = round(max(floor, 1.0 - strength * (r + d) / 2.0), 2)
    return out


def health_report(out_path, pa, pb, progress_cb, log_cb, cancel_token=None) -> dict:
    """Compare a finished merge with its parents, per block. Flags blocks whose weight magnitude fell well below
    (or rose well above) both parents — the signature of a washed-out blend — and tensors that were zeroed although
    both parents have values (what a silently-sanitised NaN looks like).
    Returns {'rows': [...], 'zeroed': [keys], 'flagged': n}."""
    guards.require_ram(512, 'checking the merged checkpoint')
    paths = [Path(out_path), Path(pa), Path(pb)]
    handles, loaded = [], []
    try:
        for p in paths:
            h, m = load_any(p, security_log=log_cb)
            if m == 'handle':
                handles.append(h)
            loaded.append((h, m, _shape_map(p, m, h)))
        (fo, mo, so), (fa, ma, sa), (fb, mb, sb) = loaded
        keys = sorted(set(so) & set(sa) & set(sb))
        slot_of, slot_names = _slot_ctx(keys)
        acc = [None] * 20
        zeroed = []
        for i, k in enumerate(keys):
            if cancel_token is not None:
                cancel_token.check()
            bi = slot_of(k)
            if not 0 <= bi < 20 or not (so[k] == sa[k] == sb[k]):
                continue
            to, ta, tb = hget(fo, mo, k), hget(fa, ma, k), hget(fb, mb, k)
            if not all(torch.is_floating_point(x) for x in (to, ta, tb)):
                continue
            n_o = float(torch.linalg.vector_norm(to.float()))
            n_a = float(torch.linalg.vector_norm(ta.float()))
            n_b = float(torch.linalg.vector_norm(tb.float()))
            if n_o == 0.0 and n_a > 0.0 and n_b > 0.0 and len(zeroed) < 20:
                zeroed.append(k)
            row = acc[bi] or {'o2': 0.0, 'a2': 0.0, 'b2': 0.0, 'n': 0}
            row['o2'] += n_o ** 2; row['a2'] += n_a ** 2; row['b2'] += n_b ** 2; row['n'] += 1
            acc[bi] = row
            if i % 25 == 0:
                progress_cb(int(5 + i / max(1, len(keys)) * 90))
                gc.collect()
        rows, flagged = [], 0
        for name, row in zip(slot_names, acc):
            if not row:
                continue
            o, a, b = math.sqrt(row['o2']), math.sqrt(row['a2']), math.sqrt(row['b2'])
            lo, hi = min(a, b), max(a, b)
            status = 'ok'
            if lo > 0 and o < 0.6 * lo or o > 1.6 * hi:
                status = 'bad'
            elif lo > 0 and o < 0.85 * lo or o > 1.25 * hi:
                status = 'warn'
            flagged += status != 'ok'
            rows.append({'block': name, 'out': o, 'a': a, 'b': b, 'status': status,
                         'vs_min': (o / lo) if lo > 0 else None})
        progress_cb(100)
        log_cb(f'Health check: {len(rows)} blocks, {flagged} flagged, {len(zeroed)} zeroed tensor(s)')
        return {'rows': rows, 'zeroed': zeroed, 'flagged': flagged}
    finally:
        for h in handles:
            _close_handle(h)
        gc.collect()


def format_health_markdown(report: dict) -> str:
    rows = report.get('rows') or []
    if not rows:
        return '*No comparable blocks were found.*'
    icon = {'ok': '✓', 'warn': '⚠', 'bad': '✕'}
    lines = ['| Block | Result | Size vs weaker parent |', '|---|---|---|']
    for r in rows:
        pct = '—' if r['vs_min'] is None else f"{r['vs_min'] * 100:.0f}%"
        lines.append(f"| {r['block']} | {icon[r['status']]} | {pct} |")
    out = ('**How to read this:** the percentage compares the overall size (strength) of the merged weights in that block '
           'with the weaker of the two parents. **About 100% is healthy** — 101% simply means 1% stronger. A block is '
           'flagged only when it falls below about 85% or goes above about 125%.\n\n' + '\n'.join(lines))
    notes = []
    if any(r['status'] != 'ok' and (r['vs_min'] or 1) < 1 for r in rows):
        notes.append('Some blocks came out weaker than both parents — a normal side effect of blending very different '
                     'weights. Try **Preserve weight strength**, or a smaller α / block weight there.')
    if any(r['status'] != 'ok' and (r['vs_min'] or 0) >= 1 for r in rows):
        notes.append('Some blocks came out much stronger than both parents. Expected for Add Difference / α above 1; '
                     'otherwise check the block weights.')
    if report.get('zeroed'):
        notes.append(f"⚠ {len(report['zeroed'])} tensor(s) are all zeros although both parents have values "
                     f"(e.g. `{report['zeroed'][0]}`) — a sign of a sanitised NaN. Re-run with the input scan enabled.")
    if not notes and not report.get('flagged'):
        notes.append('All blocks look healthy.')
    return out + '\n\n' + '\n\n'.join(notes)


def recipe_from_metadata(meta: dict) -> dict:
    """Turn the metadata of a merged file into UI settings. The metadata is untrusted text, so every field is
    validated; anything missing or odd is skipped and named in `notes`. Keys returned (all optional):
    method_label, alpha, beta, bw_text, layer_rules_text, alpha_ratio_text, use_alpha_ratio, beta_ratio_text,
    use_beta_ratio, dare_seed, preserve_norm, model_a, model_b, model_c, vae, notes."""
    notes, rec = [], {}
    meta = meta if isinstance(meta, dict) else {}
    if meta.get('tool') != 'Checkpoint x Checkpoint Merger':
        return {'notes': ['This file was not made by the checkpoint merger, so there is no recipe to load.']}

    def num(key, lo, hi):
        try:
            v = float(meta[key])
            return v if math.isfinite(v) and lo <= v <= hi else None
        except (KeyError, TypeError, ValueError):
            return None

    def vec(key):
        try:
            v = json.loads(meta[key])
            if isinstance(v, list) and len(v) == 20 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v):
                return [float(x) for x in v]
        except (KeyError, TypeError, ValueError):
            pass
        return None

    label = next((lbl for lbl, m in METHOD_OPTS if MODE_NAMES.get(m) == meta.get('merge_mode')), None)
    if label:
        rec['method_label'] = label
    else:
        notes.append('Merge method not recognised — kept your current one.')
    a = num('alpha', -2.0, 3.0)
    if a is not None:
        rec['alpha'] = a
    else:
        notes.append('This file does not record α (made by an older version) — α left unchanged.')
    bw = vec('block_weights_json')
    if bw:
        rec['bw_text'] = ','.join(f'{w:g}' for w in bw)
    beta = num('beta', 0.0, 1.0)
    if beta is None:
        beta = num('dare_droprate', 0.0, 1.0)
    if beta is None:
        beta = num('ties_trim', 0.0, 1.0)
    if beta is not None:
        rec['beta'] = beta
    for key, text_k, use_k in (('alpha_ratio_json', 'alpha_ratio_text', 'use_alpha_ratio'),
                               ('beta_ratio_json', 'beta_ratio_text', 'use_beta_ratio')):
        v = vec(key)
        if v and len(set(v)) > 1:                  # a constant ratio is just alpha / beta again
            rec[text_k], rec[use_k] = ','.join(f'{w:g}' for w in v), True
    try:
        rules = json.loads(meta.get('layer_rules_json', '[]'))
        lines = []
        for item in rules[:MAX_LAYER_RULES]:
            pat, mult = item[0], float(item[1])
            if isinstance(pat, str) and len(pat) <= MAX_LAYER_PATTERN_LEN and math.isfinite(mult) and '\n' not in pat:
                lines.append(f'{pat} = {mult:g}')
        if lines:
            rec['layer_rules_text'] = '\n'.join(lines)
    except (TypeError, ValueError, IndexError, KeyError):
        notes.append('The saved layer rules could not be read — skipped.')
    try:
        rec['dare_seed'] = int(meta['dare_seed'])
    except (KeyError, TypeError, ValueError):
        pass
    rec['preserve_norm'] = str(meta.get('preserve_norm', '')).lower() == 'true'
    for k_meta, k_rec in (('checkpoint_a', 'model_a'), ('checkpoint_b', 'model_b'), ('checkpoint_c', 'model_c'),
                          ('vae_baked', 'vae')):
        v = meta.get(k_meta)
        if isinstance(v, str) and v and v != 'none' and len(v) < 300 and '/' not in v and '\\' not in v:
            rec[k_rec] = v
    rec['notes'] = notes
    return rec



def _md_text(value, limit: int = 1500) -> str:
    """Make text from a (possibly untrusted) file header safe to show as Markdown: one line, length-capped,
    HTML-escaped and with Markdown syntax neutralised — so a downloaded checkpoint cannot inject links,
    remote images (tracking pixels) or table breaks into the inspector."""
    s = str(value).replace('\r', ' ').replace('\n', ' ')
    if len(s) > limit:
        s = s[:limit] + '…'
    s = html.escape(s, quote=False)
    return re.sub(r'([\\`*_\[\]()#!|~])', r'\\\1', s)


def _md_code(value, limit: int = 300) -> str:
    """Text for use inside a Markdown code span (where backslash escapes do not apply)."""
    s = str(value).replace('\r', ' ').replace('\n', ' ').replace('`', "'").replace('|', '\u00a6')
    return s if len(s) <= limit else s[:limit] + '…'


def format_metadata_markdown(meta: dict) -> str:
    if not meta:
        return '_No metadata found in this file — it likely was not produced by this tool, ' \
               'or metadata was stripped by another tool._'
    if 'error' in meta:
        return f'_{_md_text(meta["error"])}_'
    lines = []
    block_fields = [k for k in meta if k.endswith('_json') and 'block' in k.lower() or k.endswith('_ratio_json')]
    rule_fields = [k for k in meta if k == 'layer_rules_json']
    for k, v in meta.items():
        if k in block_fields or k in rule_fields:
            continue
        lines.append(f'- **{_md_text(k)}**: {_md_text(v)}')
    for k in block_fields:
        try:
            vals = json.loads(meta[k])
            rows = '\n'.join(f'| {n} | {float(v):.4f} |' for n, v in zip(BLOCK_NAMES, vals))
            lines.append(f'\n**{_md_text(k)}**\n\n| Block | Value |\n|---|---|\n{rows}')
        except Exception:
            lines.append(f'- **{_md_text(k)}**: (could not parse)')
    for k in rule_fields:
        try:
            rules = [(str(p), float(m)) for p, m in json.loads(meta[k])]
            if rules:
                rows = '\n'.join(f'| {n} | `{_md_code(p)}` | {m:g} |' for n, (p, m) in enumerate(rules[:200], 1))
                more = f'\n\n_…and {len(rules) - 200} more rule(s)._' if len(rules) > 200 else ''
                lines.append(f'\n**Layer rules** (later rules override earlier ones)\n\n'
                             f'| # | Pattern | Multiplier |\n|---|---|---|\n{rows}{more}')
        except Exception:
            lines.append(f'- **{_md_text(k)}**: (could not parse)')
    return '\n'.join(lines)


# ─────────────────────────────────────────────────────────────────────────
# Image Generation
# ─────────────────────────────────────────────────────────────────────────
SCHED_MAP = {
    # name: (diffusers class, use_karras_sigmas[, extra from_config settings])
    'DPM++ 2M Karras': ('DPMSolverMultistepScheduler', True),
    'DPM++ 2M': ('DPMSolverMultistepScheduler', False),
    'DPM++ 2M SDE Karras': ('DPMSolverMultistepScheduler', True, {'algorithm_type': 'sde-dpmsolver++'}),
    'DPM++ 2M SDE': ('DPMSolverMultistepScheduler', False, {'algorithm_type': 'sde-dpmsolver++'}),
    'DPM++ 3M SDE Karras': ('DPMSolverMultistepScheduler', True, {'algorithm_type': 'sde-dpmsolver++', 'solver_order': 3}),
    'DPM++ SDE Karras': ('DPMSolverSDEScheduler', True),
    'DPM++ SDE': ('DPMSolverSDEScheduler', False),
    'DPM++ Singlestep Karras': ('DPMSolverSinglestepScheduler', True),
    'Euler a': ('EulerAncestralDiscreteScheduler', False),
    'Euler': ('EulerDiscreteScheduler', False),
    'Euler Karras': ('EulerDiscreteScheduler', True),
    'Euler Trailing (for Lightning / Turbo)': ('EulerDiscreteScheduler', False, {'timestep_spacing': 'trailing'}),
    'Euler a Trailing (for Lightning / Turbo)': ('EulerAncestralDiscreteScheduler', False, {'timestep_spacing': 'trailing'}),
    'Heun': ('HeunDiscreteScheduler', False),
    'Heun Karras': ('HeunDiscreteScheduler', True),
    'LMS': ('LMSDiscreteScheduler', False),
    'LMS Karras': ('LMSDiscreteScheduler', True),
    'KDPM2': ('KDPM2DiscreteScheduler', False),
    'KDPM2 Karras': ('KDPM2DiscreteScheduler', True),
    'KDPM2 a': ('KDPM2AncestralDiscreteScheduler', False),
    'KDPM2 a Karras': ('KDPM2AncestralDiscreteScheduler', True),
    'DEIS': ('DEISMultistepScheduler', False),
    'DDIM': ('DDIMScheduler', False),
    'PNDM': ('PNDMScheduler', False),
    'UniPC': ('UniPCMultistepScheduler', False),
    'UniPC Karras': ('UniPCMultistepScheduler', True),
}

# Architecture presets (CRITIQUE.md E1). "legacy_single_file" covers the
# original SD1.5/SDXL single-checkpoint path unchanged. "local_parts" covers the
# DiT/flow-matching families, which come as three separate files (model, text
# encoder, VAE) and are built from the user's own copies by local_parts.py.
ARCH_PRESETS = {
    'auto': {'label': 'Auto-detect (SD1.5 / SDXL)', 'kind': 'legacy_single_file'},
    'sd15': {'label': 'Stable Diffusion 1.5', 'kind': 'legacy_single_file', 'force_arch': 'sd15'},
    'sdxl': {'label': 'Stable Diffusion XL', 'kind': 'legacy_single_file', 'force_arch': 'sdxl'},
    'zimage_turbo': {
        'label': 'Z-Image Turbo (Tongyi-MAI, 6B S3-DiT)',
        'kind': 'local_parts', 'pipeline_class': 'ZImagePipeline',
        'default_guidance_scale': 0.0, 'default_steps': 9,
        'notes': ('Pick three local files: the Z-Image model, the Qwen3-4B text encoder (qwen_3_4b.safetensors) and '
                  'the Flux-type VAE (ae.safetensors). Nothing is downloaded. Turbo is distilled — keep CFG at 0.0 '
                  'and steps around 9.'),
    },
    'krea2_turbo': {
        'label': 'Krea 2 Turbo (12.9B single-stream DiT, distilled)',
        'kind': 'local_parts', 'pipeline_class': 'Krea2Pipeline',
        'default_guidance_scale': 0.0, 'default_steps': 8,
        'notes': ('Pick three local files: the Krea 2 Turbo model, the Qwen3-VL-4B text encoder '
                  '(qwen3vl_4b.safetensors) and the Qwen-Image VAE (qwen_image_vae.safetensors). Nothing is '
                  'downloaded. 8 steps, CFG 0.0.'),
    },
    'krea2_raw': {
        'label': 'Krea 2 Raw (12.9B single-stream DiT, full-step)',
        'kind': 'local_parts', 'pipeline_class': 'Krea2Pipeline',
        'default_guidance_scale': 3.5, 'default_steps': 52,
        'notes': ('Same three files as Turbo, with the Raw model. 52 steps, CFG 3.5. Krea describes Raw as a base '
                  'for fine-tuning rather than for direct use.'),
    },
    'anima': {
        'label': 'Anima Base v1 (2B, Cosmos-Predict2-derived) — experimental',
        'kind': 'local_parts', 'pipeline_class': 'AnimaTextConditioner',
        'default_guidance_scale': 5.0, 'default_steps': 40,
        'notes': ('Experimental. Pick three local files: the Anima model (with its text adapter inside), the BASE '
                  'Qwen3-0.6B text encoder (qwen_3_06b_base.safetensors) and the Qwen-Image VAE. Sampling is plain '
                  'flow-matching Euler; results can differ from ComfyUI with other samplers.'),
        'experimental': True,
    },
}


def detect_pipeline_arch(path) -> str:
    path = Path(path)
    try:
        hdr = sf_header(path)
        keys = [k for k in hdr if k != '__metadata__']
        if any(k.startswith('conditioner.') or 'add_embedding' in k for k in keys):
            return 'sdxl'
        if path.stat().st_size > 5.5e9 and not any(k.startswith('cond_stage_model.') for k in keys):
            return 'sdxl'
    except Exception:
        pass
    return 'sd15'


def detect_device(prefer_bf16: bool = False):
    """(device, dtype, gpu_name). The transformer-based architectures
    (Z-Image / Krea 2 / Anima) are trained in bfloat16 and commonly produce
    NaN/black images in float16, so they ask for bf16 where the GPU has it."""
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = None
        dtype = torch.float16
        if prefer_bf16:
            try:
                if torch.cuda.is_bf16_supported():
                    dtype = torch.bfloat16
            except Exception:
                pass
        return 'cuda', dtype, name
    return 'cpu', torch.bfloat16, None


def set_scheduler(pipe, name):
    """Swap the pipeline's scheduler for the one called `name` (see SCHED_MAP). Settings the class does not know are
    simply left out; an unknown name or a class this diffusers lacks falls back to DPM++ 2M Karras, and says so."""
    import diffusers
    entry = SCHED_MAP.get(name)
    fallback = lambda: diffusers.DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    if entry is None:
        pipe.scheduler = fallback()
        return
    cls = getattr(diffusers, entry[0], None)
    if cls is None:
        pipe.scheduler = fallback()
        return
    extra = dict(entry[2]) if len(entry) > 2 else {}
    import inspect
    accepted = set(inspect.signature(cls.__init__).parameters)
    kw = {k: v for k, v in {'use_karras_sigmas': entry[1], **extra}.items() if k in accepted}
    try:
        pipe.scheduler = cls.from_config(pipe.scheduler.config, **kw)
    except Exception:
        pipe.scheduler = fallback()


def _load_with_dtype(loader, source, dtype, prefer='torch_dtype', **kw):
    """transformers 4.56+/5.x renamed `torch_dtype` to `dtype`; diffusers still
    documents `torch_dtype`. Try the preferred spelling, then the other if the
    library rejects it — so a major-version bump of either doesn't break loading."""
    other = 'dtype' if prefer == 'torch_dtype' else 'torch_dtype'
    try:
        return loader(source, **{prefer: dtype}, **kw)
    except TypeError as e:
        if prefer not in str(e) and 'unexpected keyword' not in str(e):
            raise
        return loader(source, **{other: dtype}, **kw)


def _friendly_load_error(e: Exception, what: str):
    """Turn the two most common first-run failures (gated repo, no internet)
    into actionable messages. Returns an exception to raise, or None."""
    msg = str(e)
    low = msg.lower()
    if any(x in low for x in ('401', '403', 'gated', 'access to model', 'restricted', 'authenticat', 'log in')):
        return RuntimeError(
            f'Hugging Face refused access to {what}. For gated models (Krea 2): accept the license on '
            f'the model page while logged in, then give this app a token by adding  set HF_TOKEN=hf_xxx  '
            f'to webui-user.bat. ({type(e).__name__}: {msg[:200]})')
    if any(x in low for x in ('max retries', 'connection', 'name resolution', 'offline', 'timed out',
                              "couldn't connect", 'could not connect', 'local_files_only')):
        return RuntimeError(
            f'Could not reach Hugging Face to fetch files for {what}. Repo-based models — and the reference '
            f'config diffusers needs for single-file SD1.5/SDXL checkpoints — are downloaded once, so '
            f'internet access is needed the first time. ({type(e).__name__}: {msg[:200]})')
    return None


# Generator presets whose transformer can come from one of the user's own (merged) single files, and the model type
# core/dit.py must find in that file.
# Architectures generated from three local files: model, text encoder, VAE (see local_parts.py).
TRANSFORMER_FILE_ARCHS = {'zimage_turbo': 'zimage', 'krea2_turbo': 'krea2', 'krea2_raw': 'krea2', 'anima': 'anima'}


def _call_pipeline_safely(pipe, kwargs, log_cb):
    """Some pipeline classes don't accept every kwarg (e.g. clip_skip is a
    legacy-UNet-pipeline-only concept; some flow-matching pipelines don't
    take negative_prompt). A single TypeError only ever names one bad
    kwarg at a time, so this retries in a bounded loop — strip whichever
    kwarg the error blames, try again, repeat — rather than a single retry
    that would still fail outright on a second incompatible kwarg."""
    stripped = dict(kwargs)
    removed_total = []
    STRIPPABLE = ('clip_skip', 'negative_prompt', 'callback_on_step_end',
                  'callback_on_step_end_tensor_inputs')
    for _attempt in range(len(STRIPPABLE) + 1):
        try:
            return pipe(**stripped)
        except TypeError as e:
            msg = str(e)
            removed = [k for k in STRIPPABLE if k in stripped and k in msg]
            if not removed:
                if removed_total:
                    log_cb(f'  (already retried without {", ".join(removed_total)} — '
                           f'this error is unrelated, not retrying further)')
                raise
            for k in removed:
                del stripped[k]
            removed_total.extend(removed)
    log_cb(f'  (this pipeline doesn\'t accept {", ".join(removed_total)} — retrying without them)')
    return pipe(**stripped)


def _pipeline_param_bytes(pipe) -> int:
    """Total parameter bytes across a diffusers pipeline's nn.Module components."""
    total = 0
    try:
        for comp in (getattr(pipe, 'components', None) or {}).values():
            if isinstance(comp, torch.nn.Module):
                total += sum(p.numel() * p.element_size() for p in comp.parameters())
    except Exception:
        return 0
    return total


def _largest_component_bytes(pipe) -> int:
    """Parameter bytes of the biggest single nn.Module in the pipeline (what model-offload must fit at once)."""
    best = 0
    try:
        for comp in (getattr(pipe, 'components', None) or {}).values():
            if isinstance(comp, torch.nn.Module):
                best = max(best, sum(p.numel() * p.element_size() for p in comp.parameters()))
    except Exception:
        return 0
    return best


def _try(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
        return True
    except Exception:
        return False


def _enable_vae_savers(pipe) -> None:
    """VAE slicing/tiling: harmless, and the difference between fitting and
    OOM-ing at high resolution. Newer diffusers moved these onto pipe.vae and
    deprecated the pipe-level methods, so prefer the former."""
    vae = getattr(pipe, 'vae', None)
    for vae_name, pipe_name in (('enable_slicing', 'enable_vae_slicing'), ('enable_tiling', 'enable_vae_tiling')):
        if vae is not None and hasattr(vae, vae_name):
            _try(getattr(vae, vae_name))
        elif hasattr(pipe, pipe_name):
            _try(getattr(pipe, pipe_name))


# ── Generator performance / memory modes ────────────────────────────────────
PERF_AUTO = 'Auto (recommended)'
PERF_SPEED = 'Fastest (needs the most VRAM)'
PERF_LOW = 'Low VRAM'
PERF_LOWEST = 'Lowest VRAM (slowest)'
PERF_MODES = (PERF_AUTO, PERF_SPEED, PERF_LOW, PERF_LOWEST)
PERF_HELP = (
    'Auto keeps everything on the GPU when it fits and only offloads when it does not. '
    'Fastest never trades speed for memory unless the model would not fit at all. '
    'Low VRAM moves each part (text encoder, UNet/transformer, VAE) onto the GPU only while it runs. '
    'Lowest VRAM streams it layer by layer — the smallest footprint, several times slower.')


def plan_memory_strategy(mode: str, device: str, need_bytes: int, largest_bytes: int,
                         free_bytes: Optional[int], total_bytes: Optional[int]) -> dict:
    """Decide how to hold a pipeline in memory. Pure function (no torch/GPU calls) so it is easy to test.

    Returns {'offload': 'none'|'model'|'sequential', 'attention_slicing': bool, 'fast_kernels': bool}.
      * 'model'      = diffusers enable_model_cpu_offload (whole components swap in and out; small slowdown)
      * 'sequential' = enable_sequential_cpu_offload (layer by layer; fits almost anything, much slower)
    Whatever the mode, a model that cannot fit is never left to OOM: it is offloaded instead.
    """
    mode = mode if mode in PERF_MODES else PERF_AUTO
    if device != 'cuda':
        return {'offload': 'none', 'attention_slicing': True, 'fast_kernels': False}
    GB = 1024 ** 3
    fits_whole = free_bytes is None or not need_bytes or need_bytes * 1.2 <= free_bytes
    fits_parts = free_bytes is None or not largest_bytes or largest_bytes * 1.3 <= free_bytes
    if mode == PERF_LOWEST:
        offload = 'sequential'
    elif mode == PERF_LOW:
        offload = 'model' if fits_parts else 'sequential'
    elif fits_whole:
        offload = 'none'
    else:
        offload = 'model' if fits_parts else 'sequential'
    small = total_bytes is not None and total_bytes < (12 if mode in (PERF_LOW, PERF_LOWEST) else 8) * GB
    return {
        'offload': offload,
        # slicing costs 10-30 % speed: only when the card is small (never in Fastest mode)
        'attention_slicing': bool(small and mode != PERF_SPEED),
        # TF32 / cuDNN autotune / channels-last: pure speed-ups, only worth it when the model is resident
        'fast_kernels': offload == 'none' and mode in (PERF_AUTO, PERF_SPEED),
    }


def _apply_fast_kernels(pipe, aggressive: bool, log_cb) -> None:
    """Safe CUDA speed-ups. TF32 only affects float32 maths (e.g. the SDXL VAE's fp32 upcast) on Ampere+ cards.
    `aggressive` (Fastest mode) also turns on cuDNN autotune and channels-last memory layout — these can help,
    but autotune re-tunes for every new image size, so they are not on by default."""
    _try(lambda: setattr(torch.backends.cuda.matmul, 'allow_tf32', True))
    _try(lambda: setattr(torch.backends.cudnn, 'allow_tf32', True))
    if not aggressive:
        return
    _try(lambda: setattr(torch.backends.cudnn, 'benchmark', True))
    done = []
    for name in ('unet', 'vae'):
        comp = getattr(pipe, name, None)
        if isinstance(comp, torch.nn.Module) and _try(comp.to, memory_format=torch.channels_last):
            done.append(name)
    if done:
        log_cb(f'  Speed: channels-last enabled for {", ".join(done)}; cuDNN autotune on')


def diffusers_clip_skip(clip_skip, is_sdxl: bool):
    """Translate the WebUI "Clip skip" number (1 = none) into the value diffusers expects, as A1111 / Forge do.

    SD1.5: 2 means "use the second-to-last layer", which diffusers calls 1.
    SDXL / Pony / Illustrious: these already use the second-to-last layer, and diffusers counts from THERE, so
    passing ``value - 1`` went one layer too deep (washed out, "burnt" pictures at 2). Forge uses the layer
    ``max(2, value)`` from the end, so 1 and 2 are the normal picture and 3 goes one layer deeper."""
    cs = max(1, int(clip_skip))
    if is_sdxl:
        return cs - 2 if cs > 2 else None
    return cs - 1 if cs > 1 else None


class ImageGenSession:
    """Holds one loaded diffusers pipeline so repeated generations don't
    reload the checkpoint from disk each time. One instance lives in each
    browser session (gr.State), BUT at most one pipeline is ever resident in
    the whole process: loading in one session first unloads whatever another
    session (e.g. a stale, reloaded or forgotten browser tab) still holds.
    Without that, every page reload that is followed by a "Load" would add
    another multi-GB pipeline to VRAM/RAM that nothing ever frees."""

    _live: "weakref.WeakSet[ImageGenSession]" = weakref.WeakSet()

    def __init__(self):
        self.pipe = None
        self.arch = None
        self.kind = None
        self.device = 'cpu'
        self.dtype = torch.bfloat16
        self.loaded_name = None
        self.offloaded = False
        self.offload_kind = 'none'
        self.perf_mode = PERF_AUTO
        ImageGenSession._live.add(self)

    def unload(self):
        # Deliberately NOT pipe.to('cpu') first: for a multi-GB model that
        # copies the whole thing VRAM -> system RAM just before discarding it,
        # which can itself exhaust RAM (and breaks CPU-offload hooks).
        self.pipe = None
        self.arch = self.kind = self.loaded_name = None
        self.offloaded = False
        self.offload_kind = 'none'
        guards.release_gpu_memory()

    def load(self, *args, **kwargs):
        """Load a pipeline (see _load_inner). Whatever goes wrong half-way, the partly built pipeline is released
        at once — its frame locals are cleared, so VRAM/RAM is not held until the traceback is garbage-collected.
        A failure in the early checks (missing file, wrong model type, no disk space) keeps the model already loaded."""
        previous = self.pipe
        try:
            return self._load_inner(*args, **kwargs)
        except BaseException as e:
            import traceback
            try:
                traceback.clear_frames(e.__traceback__)
            except Exception:
                pass
            if self.pipe is not previous:     # past unload(): whatever is half-built goes
                self.pipe = None
            previous = None
            gc.collect()
            guards.release_gpu_memory()
            raise

    def _load_inner(self, checkpoint_path, scheduler_name, log_cb, progress_cb=lambda p: None,
                    arch_key='auto', text_encoder_override=None, vae_override=None, cancel_token=None,
                    perf_mode=PERF_AUTO, transformer_file=None):
        guards.require_ram(1024, 'loading an image-generation pipeline')
        if perf_mode not in PERF_MODES:
            perf_mode = PERF_AUTO
        preset = ARCH_PRESETS.get(arch_key, ARCH_PRESETS['auto'])
        dev, dtype, gpu_name = detect_device(prefer_bf16=(preset['kind'] != 'legacy_single_file'))

        # Every CHEAP, FAST check runs BEFORE unload(): a missing file, a typo'd
        # repo id, a diffusers version too old for this architecture, or not
        # enough disk for the download must never cost you a model that is
        # already loaded and working.
        if preset['kind'] == 'legacy_single_file':
            path = Path(checkpoint_path)
            if not path.exists():
                raise ValueError(f'Checkpoint file not found: {path}')
            _d = dit.detect_file(path) if path.suffix.lower() == '.safetensors' else None
            if _d is not None:
                raise ValueError(
                    f'{path.name} is a {_d.label} file, not an SD1.5 / SDXL checkpoint. '
                    + ('Choose ' + _d.label + ' under Architecture, then pick this file under Model file.'
                       if _d.arch in TRANSFORMER_FILE_ARCHS.values()
                       else 'Choose Anima under Architecture, then pick this file under Model file.'))
        else:
            import importlib
            diffusers_mod = importlib.import_module('diffusers')
            if getattr(diffusers_mod, preset['pipeline_class'], None) is None:
                raise RuntimeError(
                    f'Your installed `diffusers` does not have {preset["pipeline_class"]} yet. This '
                    f'architecture needs a very recent diffusers release — try: '
                    f'pip install -U diffusers transformers')
            # header-only checks of all three files, so a wrong pick never costs the model already in memory
            parts_bytes = local_parts.check_parts(TRANSFORMER_FILE_ARCHS[arch_key], transformer_file,
                                                  text_encoder_override, vae_override)
        if cancel_token is not None:
            cancel_token.check()

        for other in list(ImageGenSession._live):
            if other is not self and other.pipe is not None:
                log_cb('  (unloading the model still held by another browser tab/session first)')
                other.unload()
        self.unload()

        with guards.gpu_oom_guard('loading the checkpoint'):
            if preset['kind'] == 'legacy_single_file':
                path = Path(checkpoint_path)
                arch = preset.get('force_arch') or detect_pipeline_arch(path)
                progress_cb(20)
                log_cb(f'Loading {path.name} as {arch.upper()} on {dev.upper()}...')
                try:
                    if arch == 'sdxl':
                        from diffusers import StableDiffusionXLPipeline
                        pipe = _load_with_dtype(
                            StableDiffusionXLPipeline.from_single_file, str(path), dtype, 'torch_dtype',
                            use_safetensors=path.suffix.lower() == '.safetensors', low_cpu_mem_usage=True)
                    else:
                        from diffusers import StableDiffusionPipeline
                        pipe = _load_with_dtype(
                            StableDiffusionPipeline.from_single_file, str(path), dtype, 'torch_dtype',
                            load_safety_checker=False, low_cpu_mem_usage=True)
                except Exception as e:
                    fe = _friendly_load_error(e, path.name)
                    if fe is not None:
                        raise fe from e
                    raise
                progress_cb(70)
                set_scheduler(pipe, scheduler_name)
                loaded_label = path.name
            else:
                arch = arch_key
                log_cb(f'Loading {preset["label"]} on {dev.upper()} from local files...')
                if preset.get('experimental'):
                    log_cb(f'⚠ {preset.get("notes", "This architecture is experimental.")}')
                # weights are converted one tensor at a time, so the files' own size is about the peak
                guards.require_ram(int(parts_bytes / 1e6 * 1.15) + 512, f'loading {preset["label"]}')
                try:
                    pipe = local_parts.build_pipeline(arch_key, transformer_file, text_encoder_override,
                                                      vae_override, dtype, log_cb, progress_cb,
                                                      cancel_token=cancel_token)
                except (ValueError, guards.OperationCancelled):
                    raise
                except KeyError as e:
                    raise ValueError(f'One of the chosen files is not complete for {preset["label"]}: '
                                     f'the tensor {e} is missing.') from e
                loaded_label = Path(transformer_file).name

            offload_kind = 'none'
            vi = guards.vram_info() if dev == 'cuda' else None
            need = _pipeline_param_bytes(pipe)
            plan = plan_memory_strategy(perf_mode, dev, need, _largest_component_bytes(pipe),
                                        vi[0] if vi else None, vi[1] if vi else None)
            if dev == 'cpu':
                torch.set_num_threads(resources.threads(for_generation=True))  # the resource mode's CPU share (leaves a core for the UI)
            else:
                wanted = plan['offload']
                if wanted != 'none':
                    # accelerate is required by diffusers' offload hooks. Try the requested level, then the
                    # next lighter one, and only then a plain GPU load — an offload failure must not be fatal.
                    try:
                        import accelerate  # noqa: F401
                        order = ['sequential', 'model'] if wanted == 'sequential' else ['model']
                        for level in order:
                            try:
                                if level == 'sequential':
                                    pipe.enable_sequential_cpu_offload()
                                else:
                                    pipe.enable_model_cpu_offload()
                                offload_kind = level
                                break
                            except Exception as e:
                                log_cb(f'  ⚠ {level} offload unavailable ({type(e).__name__}: {e})')
                    except Exception as e:
                        log_cb(f'  ⚠ CPU offload unavailable ({type(e).__name__}: {e}); trying a plain GPU load.')
                    if offload_kind != 'none':
                        why = ('chosen mode' if perf_mode in (PERF_LOW, PERF_LOWEST) else
                               f'model needs ~{need / 1e9:.1f} GB but only {vi[0] / 1e9:.1f} GB of VRAM is free'
                               if vi else 'not enough VRAM')
                        log_cb(f'  Memory: {offload_kind} CPU offload ({why}) — slower, but it fits.')
                if offload_kind == 'none':
                    pipe.to(dev)
                    if plan['fast_kernels']:
                        _apply_fast_kernels(pipe, perf_mode == PERF_SPEED, log_cb)
            if plan['attention_slicing'] and hasattr(pipe, 'enable_attention_slicing'):
                _try(pipe.enable_attention_slicing)
            _enable_vae_savers(pipe)
            if dev == 'cuda' and offload_kind == 'none' and hasattr(pipe, 'enable_xformers_memory_efficient_attention'):
                _try(pipe.enable_xformers_memory_efficient_attention)   # optional; absent on most Windows setups
            offloaded = offload_kind != 'none'

        self.pipe, self.arch, self.kind = pipe, arch, preset['kind']
        self.device, self.dtype, self.loaded_name, self.offloaded = dev, dtype, loaded_label, offloaded
        self.offload_kind, self.perf_mode = offload_kind, perf_mode
        dev_label = f'GPU ({gpu_name})' if dev == 'cuda' and gpu_name else dev.upper()
        dtype_label = 'FP16' if dtype == torch.float16 else 'BF16'
        progress_cb(100)
        mem_label = {'none': '', 'model': ' · CPU offload', 'sequential': ' · sequential offload'}[offload_kind]
        log_cb(f'✓ {loaded_label} -> {dev_label} · {dtype_label} · '
               f'{arch.upper() if isinstance(arch, str) else arch}{mem_label}')
        return arch, dev_label

    def generate_stream(self, prompt, negative_prompt, steps, cfg, width, height, seed, n_images,
                        clip_skip, scheduler_name, progress_cb, log_cb,
                        cancel_token=None, preview_cb=None):
        """Streaming generator: yields ('image', PIL.Image, index, seed) as soon
        as each image finishes — the caller saves/displays each one
        immediately. Live previews go through preview_cb during denoising.
        Raises guards.OperationCancelled cleanly if cancelled (images already
        yielded are kept by the caller)."""
        if self.pipe is None:
            raise ValueError('Load a checkpoint first.')
        import random
        width, height, steps, cfg, n_images, clip_skip = guards.clamp_generation_request(
            width, height, steps, cfg, n_images, clip_skip, log_cb=log_cb)
        try:
            seed = int(seed) if seed is not None and int(seed) >= 0 else random.randint(0, 2 ** 31 - 1)
        except (TypeError, ValueError):
            seed = random.randint(0, 2 ** 31 - 1)
        seed = seed % 2147483647

        is_legacy = self.kind == 'legacy_single_file'
        if is_legacy:
            set_scheduler(self.pipe, scheduler_name)
        # Round to a multiple of 16: legacy SD1.5/SDXL only need 8, but the
        # Flux-family-derived architectures (vae_scale_factor 16) silently round
        # non-aligned requests themselves. Doing it here means what the app says
        # it generates is what is actually generated, for every architecture.
        gen_w = max(64, width // 16 * 16)
        gen_h = max(64, height // 16 * 16)
        clip_skip_val = diffusers_clip_skip(clip_skip, is_sdxl=is_legacy and getattr(self.pipe, 'text_encoder_2', None) is not None)
        if (gen_w, gen_h) != (width, height):
            log_cb(f'  (requested {width}x{height} rounded to {gen_w}x{gen_h} — '
                   f'required to be a multiple of 16)')
        log_cb(f'Generating {n_images} image(s) at {gen_w}x{gen_h}, {steps} steps, seed={seed}...')

        for img_idx in range(n_images):
            if cancel_token is not None:
                cancel_token.check()
            this_seed = seed + img_idx
            gen = torch.Generator(self.device).manual_seed(this_seed)

            def _cb(pipe, step, timestep, cb_kwargs, _i=img_idx):
                if cancel_token is not None:
                    cancel_token.check()
                frac = (_i + (step + 1) / max(steps, 1)) / n_images
                progress_cb(min(0.97, frac))
                if preview_cb is not None and step % 3 == 0 and 'latents' in cb_kwargs:
                    prev = guards.approx_latents_to_preview(cb_kwargs['latents'])
                    if prev is not None:
                        preview_cb(prev, _i)
                return cb_kwargs

            call_kwargs = dict(
                prompt=prompt, width=gen_w, height=gen_h,
                num_inference_steps=steps, guidance_scale=float(cfg), num_images_per_prompt=1,
                generator=gen, callback_on_step_end=_cb,
                callback_on_step_end_tensor_inputs=['latents'],
            )
            if negative_prompt:
                call_kwargs['negative_prompt'] = negative_prompt
            if is_legacy:
                call_kwargs['clip_skip'] = clip_skip_val

            with guards.gpu_oom_guard(f'generating image {img_idx + 1}/{n_images}'):
                out = _call_pipeline_safely(self.pipe, call_kwargs, log_cb)
            img = out.images[0]
            del out
            guards.release_gpu_memory()
            yield ('image', img, img_idx, this_seed)

        log_cb(f'✓ Generated {n_images} image(s) — seed {seed}')

    def generate(self, prompt, negative_prompt, steps, cfg, width, height, seed, n_images,
                 clip_skip, scheduler_name, progress_cb, log_cb, cancel_token=None):
        """Non-streaming convenience wrapper over generate_stream() for
        scripts that just want the final list."""
        results, seeds = [], None
        for kind, img, idx, this_seed in self.generate_stream(
                prompt, negative_prompt, steps, cfg, width, height, seed, n_images,
                clip_skip, scheduler_name, progress_cb, log_cb, cancel_token=cancel_token):
            if kind == 'image':
                results.append(img)
                if seeds is None:
                    seeds = this_seed
        return results, seeds


# ─────────────────────────────────────────────────────────────────────────
# LoRA quality tools: impact map, strength advice, overcook check, stack conflicts, recipe reuse
# ─────────────────────────────────────────────────────────────────────────
# Rules of thumb (NOT measured limits): the relative change a bake makes to the weights it touches,
# sqrt(sum |delta|^2 / sum |W|^2). Typical style/character LoRAs sit around a few percent at strength 1.
LORA_REL_STRONG = 0.12       # above this the bake is "strong" — fine for a deliberate style, risky when stacked
LORA_REL_HIGH = 0.25         # above this the checkpoint is very likely distorted ("overcooked")
LORA_SPIKE = 1.6             # a block that changes this many times more than the LoRA's own median is a spike
LORA_CLASH_COS = -0.15       # blocks where two LoRAs push in clearly opposite directions
LORA_REINFORCE_COS = 0.35    # ... or clearly in the same direction (their strengths add up)


LORA_TOLERANCE = 1.05        # 5 % grace around the "strong" line so a value sitting on it is not nagged about


def lora_level(rel: float) -> str:
    return ('overcooked' if rel >= LORA_REL_HIGH
            else ('strong' if rel > LORA_REL_STRONG * LORA_TOLERANCE else 'ok'))


def analyze_loras(base_p, lora_paths, progress_cb, log_cb, cancel_token=None) -> dict:
    """Look at 1-4 LoRA / LoKr / LoHA files against a base checkpoint WITHOUT baking anything.
    One streamed pass over the targeted tensors, accumulating per block (0-19, as everywhere else):
      delta2 = sum |delta|^2 at strength 1 (alpha/rank already applied), w2 = sum |W|^2 of the touched tensors,
      and for every pair of LoRAs: dot = <delta_a, delta_b>, plus both delta2 on the shared tensors.
    Returns {'is_xl', 'loras': [...], 'pairs': [...]} — see keys below; pure numbers, no formatting."""
    _check_inputs(base_p, *lora_paths)
    guards.require_ram(768, 'analysing LoRAs')
    base_p = Path(base_p)
    if base_p.suffix.lower() != '.safetensors':
        raise ValueError('LoRA analysis needs a .safetensors base checkpoint.')
    paths = [Path(p) for p in lora_paths]
    with ExitStack() as stack:
        bf = stack.enter_context(safe_open(str(base_p), framework='pt', device='cpu'))
        ck_keys = list(bf.keys())
        dinfo = dit.detect(ck_keys)
        layout = dit.Layout(ck_keys) if dinfo else None
        if dinfo:
            hdr_ = sf_header(base_p)
            dres = dit.LoraResolver(ck_keys, {k: tuple(v['shape']) for k, v in hdr_.items() if k != '__metadata__'})
            is_xl = False
            resolve = None
        else:
            resolve, is_xl = _make_lora_resolver(ck_keys)
        slot_names = DIT_BLOCK_NAMES if dinfo else BLOCK_NAMES
        handles, maps = [], []
        for lp in paths:
            h = stack.enter_context(safe_open(str(lp), framework='pt', device='cpu'))
            handles.append(h)
            pairs, dora = _collect_lora_modules(h)
            maps.append((pairs, dora))
        n = len(paths)
        by_key = {}                                        # checkpoint key -> {lora index: info}
        stats = []
        for li, (pairs, dora) in enumerate(maps):
            kinds, ranks, ratios, skipped, mapped = {'lora': 0, 'lokr': 0, 'loha': 0}, [], [], 0, 0
            for b, info in pairs.items():
                if not any(x in info for x in ('down', 'up', 'lokr_w1', 'lokr_w1_a', 'hada_w1_a')):
                    continue
                if dinfo:
                    plan = dres.resolve(b)
                    if plan is None:
                        skipped += 1
                        continue
                    mapped += 1
                    for tg in plan.targets:
                        by_key.setdefault(tg.key, {}).setdefault(li, []).append((info, plan, tg))
                else:
                    key = resolve(b)
                    if key is None:
                        skipped += 1
                        continue
                    mapped += 1
                    by_key.setdefault(key, {}).setdefault(li, []).append((info, None, None))
                try:
                    if 'down' in info:
                        kinds['lora'] += 1
                        r = int(handles[li].get_slice(info['down']).get_shape()[0])
                        ranks.append(r)
                        if 'alpha' in info:
                            ratios.append(float(handles[li].get_tensor(info['alpha']).item()) / max(1, r))
                    elif 'hada_w1_a' in info:
                        kinds['loha'] += 1
                        r = int(handles[li].get_slice(info['hada_w1_b']).get_shape()[0])
                        ranks.append(r)
                        if 'alpha' in info:
                            ratios.append(float(handles[li].get_tensor(info['alpha']).item()) / max(1, r))
                    else:
                        kinds['lokr'] += 1
                except Exception:
                    pass
            ranks.sort()
            ratios.sort()
            stats.append({'name': paths[li].name, 'kinds': kinds, 'modules': len(pairs), 'mapped': mapped,
                          'skipped': skipped, 'dora': len(dora),
                          'rank_min': ranks[0] if ranks else None, 'rank_max': ranks[-1] if ranks else None,
                          'alpha_over_rank': ratios[len(ratios) // 2] if ratios else None,
                          'blocks': [None] * 20})
        acc = [[None] * 20 for _ in range(n)]
        pacc = {(i, j): [None] * 20 for i in range(n) for j in range(i + 1, n)}
        pshared = {(i, j): 0 for i in range(n) for j in range(i + 1, n)}
        keys = sorted(by_key)
        for ki, key in enumerate(keys):
            if cancel_token is not None:
                cancel_token.check()
            bi = layout.slot(key) if layout else blk_idx(key)
            if not 0 <= bi < 20:
                continue
            w = bf.get_tensor(key)
            if not torch.is_floating_point(w):
                continue
            w2 = float(w.float().pow(2).sum())
            deltas = {}
            for li, entries in by_key[key].items():
                d = None
                for info, plan, tg in entries:
                    try:
                        got = lora_module_delta(handles[li], info, plan.delta_shape if plan else w.shape, log_cb, key)
                    except Exception as e:
                        log_cb(f'  ⚠ could not read one module of {paths[li].name}: {e}')
                        got = None
                    if got is None:
                        continue
                    raw, sc = got
                    part = raw * sc
                    if tg is not None and (tg.src is not None or tg.dst is not None):
                        if tg.src is not None:
                            part = part[tg.src]
                        full = torch.zeros(w.shape, dtype=part.dtype)
                        if tg.dst is not None:
                            full[tg.dst] = part
                        else:
                            full = part
                        part = full
                    d = part if d is None else d + part
                if d is None:
                    continue
                deltas[li] = d
                row = acc[li][bi] or {'delta2': 0.0, 'w2': 0.0, 'n': 0}
                row['delta2'] += float(d.pow(2).sum())
                row['w2'] += w2
                row['n'] += 1
                acc[li][bi] = row
            idx = sorted(deltas)
            for a_i in range(len(idx)):
                for b_i in range(a_i + 1, len(idx)):
                    i, j = idx[a_i], idx[b_i]
                    pr = pacc[(i, j)][bi] or {'dot': 0.0, 'di2': 0.0, 'dj2': 0.0, 'n': 0}
                    pr['dot'] += float((deltas[i] * deltas[j]).sum())
                    pr['di2'] += float(deltas[i].pow(2).sum())
                    pr['dj2'] += float(deltas[j].pow(2).sum())
                    pr['n'] += 1
                    pacc[(i, j)][bi] = pr
                    pshared[(i, j)] += 1
            del deltas, w
            if ki % 20 == 0:
                progress_cb(int(5 + ki / max(1, len(keys)) * 90))
                gc.collect()
        out_l = []
        for li, st in enumerate(stats):
            tot_d, tot_w = 0.0, 0.0
            for bi, row in enumerate(acc[li]):
                if row and row['w2'] > 0:
                    st['blocks'][bi] = {'name': slot_names[bi], 'n': row['n'], 'delta2': row['delta2'],
                                        'w2': row['w2'], 'rel': math.sqrt(row['delta2'] / row['w2'])}
                    tot_d += row['delta2']
                    tot_w += row['w2']
            st['delta2'], st['w2'] = tot_d, tot_w
            st['rel_total'] = math.sqrt(tot_d / tot_w) if tot_w > 0 else 0.0
            out_l.append(st)
        out_p = []
        for (i, j), rows in pacc.items():
            blocks = []
            for bi, r in enumerate(rows):
                if r and r['di2'] > 0 and r['dj2'] > 0:
                    blocks.append({'name': slot_names[bi], 'n': r['n'], 'dot': r['dot'], 'di2': r['di2'],
                                   'dj2': r['dj2'],
                                   'cos': max(-1.0, min(1.0, r['dot'] / math.sqrt(r['di2'] * r['dj2'])))})
                else:
                    blocks.append(None)
            tdot = sum(b['dot'] for b in blocks if b)
            tdi = sum(b['di2'] for b in blocks if b)
            tdj = sum(b['dj2'] for b in blocks if b)
            cos_t = max(-1.0, min(1.0, tdot / math.sqrt(tdi * tdj))) if tdi > 0 and tdj > 0 else 0.0
            out_p.append({'a': i, 'b': j, 'shared': pshared[(i, j)], 'blocks': blocks, 'cos_total': cos_t})
        progress_cb(100)
        log_cb(f'✓ Analysed {len(keys)} targeted tensors from {n} LoRA file(s)')
        return {'is_xl': is_xl, 'model': (dinfo.label if dinfo else None), 'loras': out_l, 'pairs': out_p}


def suggest_lora_blocks(lora: dict, floor: float = 0.4) -> list:
    """Per-block weights (20) that flatten the SPIKES in one LoRA's footprint: a block whose relative change is
    more than LORA_SPIKE x the LoRA's own median is pulled down to that ceiling (never below `floor`); every other
    block stays 1.0. Keeps the LoRA's character while taming the layers most likely to burn."""
    have = [b for b in lora['blocks'] if b]
    out = [1.0] * 20
    if len(have) < 3:
        return out
    rels = sorted(b['rel'] for b in have)
    med = rels[len(rels) // 2]
    if med <= 0:
        return out
    cap = LORA_SPIKE * med
    for i, b in enumerate(lora['blocks']):
        if b and b['rel'] > cap:
            out[i] = round(max(floor, cap / b['rel']), 2)
    return out


def predict_bake(report: dict, weights, bw_vec, unet_w: float = 1.0, te_w: float = 1.0, duck=None) -> dict:
    """Predict the result of a bake from `analyze_loras` — no tensors touched. Per block, the combined change is
    sum_i s_i^2 |d_i|^2 + 2 sum_{i<j} s_i s_j <d_i, d_j>  with s_i = weight_i x block weight x (UNet|text) multiplier
    (x optional per-LoRA block multipliers `duck`). Returns {'blocks': [rel|None]*20, 'rel_total', 'level'}."""
    loras = report['loras']
    n = len(loras)
    weights = list(weights)[:n] + [1.0] * max(0, n - len(weights))
    pair_idx = {(p['a'], p['b']): p for p in report['pairs']}
    blocks, td, tw = [None] * 20, 0.0, 0.0
    for bi in range(20):
        rows = [l['blocks'][bi] for l in loras]
        if not any(rows):
            continue
        m = (te_w if bi == 0 else unet_w) * float(bw_vec[bi])
        s = [weights[i] * m * (duck[i][bi] if duck and duck[i] else 1.0) for i in range(n)]
        d2 = sum(s[i] ** 2 * rows[i]['delta2'] for i in range(n) if rows[i])
        for (i, j), p in pair_idx.items():
            pb = p['blocks'][bi]
            if pb:
                d2 += 2 * s[i] * s[j] * pb['dot']
        d2 = max(0.0, d2)
        w2 = max(r['w2'] for r in rows if r)
        blocks[bi] = math.sqrt(d2 / w2) if w2 > 0 else 0.0
        td += d2
        tw += w2
    rel = math.sqrt(td / tw) if tw > 0 else 0.0
    return {'blocks': blocks, 'rel_total': rel, 'level': lora_level(rel)}


def advise_strength(rel_total: float) -> float:
    """Multiplier (<= 1) to apply to every LoRA weight to bring the overall change back to LORA_REL_STRONG.
    The change scales linearly with strength, so this is exact for the prediction."""
    if rel_total <= LORA_REL_STRONG * LORA_TOLERANCE or rel_total <= 0:
        return 1.0
    return round(max(0.2, LORA_REL_STRONG / rel_total), 2)


def equalize_weights(report: dict, weights) -> list:
    """Make several LoRAs equally 'loud': each weight is multiplied by (geometric-mean impact / its own impact),
    limited to 0.25x-4x. Only meaningful for 2+ LoRAs; one LoRA is returned unchanged."""
    loras = report['loras']
    w = [float(x) for x in weights][:len(loras)]
    rels = [l['rel_total'] for l in loras]
    if len(loras) < 2 or any(r <= 0 for r in rels):
        return w
    ref = math.exp(sum(math.log(r) for r in rels) / len(rels))
    return [round(wi * max(0.25, min(4.0, ref / r)), 3) for wi, r in zip(w, rels)]


def _eff_cos(pb: dict, wa: float, wb: float) -> float:
    """Cosine of the two LoRAs' *applied* changes: a negative weight flips a LoRA, so two LoRAs whose files
    oppose each other actually reinforce when one of them is used at a negative weight."""
    return pb['cos'] if wa * wb >= 0 else -pb['cos']


def suggest_duck(report: dict, weights, floor: float = 0.4) -> list:
    """Per-LoRA block multipliers that resolve clashes. In every block where two LoRAs oppose each other
    (cosine below LORA_CLASH_COS) the one contributing LESS there is turned down by (1 + cosine), never below
    `floor`. Returns one 20-vector per LoRA (all 1.0 when nothing clashes)."""
    n = len(report['loras'])
    weights = list(weights)[:n] + [1.0] * max(0, n - len(weights))
    duck = [[1.0] * 20 for _ in range(n)]
    for p in report['pairs']:
        for bi, pb in enumerate(p['blocks']):
            if not pb:
                continue
            cos = _eff_cos(pb, weights[p['a']], weights[p['b']])
            if cos >= LORA_CLASH_COS:
                continue
            ci = weights[p['a']] ** 2 * pb['di2']
            cj = weights[p['b']] ** 2 * pb['dj2']
            weak = p['a'] if ci < cj else p['b']
            duck[weak][bi] = round(min(duck[weak][bi], max(floor, 1.0 + cos)), 2)
    return duck


def stack_findings(report: dict, weights=None) -> list:
    """Plain-language findings about LoRA pairs: [(kind, text)], kind in {'clash','reinforce','info'}.
    With `weights`, a negative weight is taken into account (it flips that LoRA's direction)."""
    out = []
    loras = report['loras']
    weights = list(weights) if weights is not None else [1.0] * len(loras)
    for p in report['pairs']:
        sg = 1.0 if weights[p['a']] * weights[p['b']] >= 0 else -1.0
        a, b = loras[p['a']]['name'], loras[p['b']]['name']
        if p['shared'] == 0:
            out.append(('info', f'{a} and {b} change different layers — no conflict possible.'))
            continue
        clash = [pb['name'] for pb in p['blocks'] if pb and sg * pb['cos'] < LORA_CLASH_COS]
        reinf = [pb['name'] for pb in p['blocks'] if pb and sg * pb['cos'] > LORA_REINFORCE_COS]
        if clash:
            out.append(('clash', f'{a} and {b} push in opposite directions in {", ".join(clash)}. '
                                 f'This is a common cause of melted faces and broken hands — use "Resolve clashes".'))
        if reinf:
            out.append(('reinforce', f'{a} and {b} push the same way in {", ".join(reinf)}: their strengths add up '
                                     f'there, so lower both a little (or use "Equalise").'))
        if not clash and not reinf:
            out.append(('info', f'{a} and {b} overlap on {p["shared"]} layers without clearly fighting '
                                f'(overall similarity {sg * p["cos_total"]:+.2f}).'))
    return out


def lora_bake_check(base_p, out_p, progress_cb, log_cb, cancel_token=None) -> dict:
    """After a bake: how far did the checkpoint really move? Compares the output with its base over the tensors
    that actually changed, per block, and counts values stuck at the FP16 limit and non-finite values.
    Returns {'blocks', 'rel_total', 'level', 'changed', 'saturated', 'nonfinite', 'advice'}."""
    guards.require_ram(512, 'checking the baked checkpoint')
    with safe_open(str(base_p), framework='pt', device='cpu') as fb, safe_open(str(out_p), framework='pt', device='cpu') as fo:
        kb, ko = set(fb.keys()), list(fo.keys())
        slot_of, slot_names = _slot_ctx(ko)
        acc = [None] * 20
        changed = saturated = nonfinite = 0
        for i, k in enumerate(ko):
            if cancel_token is not None:
                cancel_token.check()
            if k not in kb:
                continue
            bi = slot_of(k)
            if not 0 <= bi < 20:
                continue
            wo = fo.get_tensor(k)
            if not torch.is_floating_point(wo):
                continue
            wb = fb.get_tensor(k)
            if wb.shape != wo.shape:
                continue
            wo, wb = wo.float(), wb.float()
            nonfinite += int((~torch.isfinite(wo)).sum())
            saturated += int((wo.abs() >= 65000.0).sum())
            w2 = float(wb.pow(2).sum())
            d2 = float((wo - wb).pow(2).sum())
            if w2 > 0 and math.sqrt(d2 / w2) > 2e-3:          # above FP16 rounding noise
                row = acc[bi] or {'d2': 0.0, 'w2': 0.0, 'n': 0}
                row['d2'] += d2
                row['w2'] += w2
                row['n'] += 1
                acc[bi] = row
                changed += 1
            del wo, wb
            if i % 40 == 0:
                progress_cb(int(5 + i / max(1, len(ko)) * 90))
                gc.collect()
    blocks = [None if not r else {'name': slot_names[bi], 'n': r['n'], 'rel': math.sqrt(r['d2'] / r['w2'])}
              for bi, r in enumerate(acc)]
    td = sum(r['d2'] for r in acc if r)
    tw = sum(r['w2'] for r in acc if r)
    rel = math.sqrt(td / tw) if tw > 0 else 0.0
    level = lora_level(rel)
    if nonfinite or saturated:
        level = 'overcooked'
    mult = advise_strength(rel)
    advice = ''
    if nonfinite or saturated:
        advice = (f'{nonfinite} non-finite and {saturated} saturated (FP16 limit) values were found — '
                  f'the bake is damaged. Lower the LoRA weights'
                  + (f' (about x{mult:g} to start)' if mult < 1 else '') + ' and bake again.')
    elif level != 'ok':
        advice = (f'The touched weights moved by {rel * 100:.0f}%. Multiply every LoRA weight by about x{mult:g} '
                  f'(e.g. 0.8 -> {0.8 * mult:.2f}), or use "Suggest strength" to tame only the spiking blocks.')
    progress_cb(100)
    return {'blocks': blocks, 'rel_total': rel, 'level': level, 'changed': changed, 'saturated': saturated,
            'nonfinite': nonfinite, 'advice': advice}


def lora_recipe_from_metadata(meta: dict) -> dict:
    """Settings stored in a LoRA-baked file's metadata -> UI values (every field validated; problems go in `notes`).
    Keys (all optional): base, loras [(name, weight)], unet_w, te_w, bw_text, layer_rules_text, final_blend,
    blend_bw_text, equalised, notes."""
    meta = meta if isinstance(meta, dict) else {}
    if meta.get('tool') != 'Checkpoint + LoRA Merger':
        return {'notes': ['This file was not made by the LoRA baker, so there is no recipe to load.']}
    rec, notes = {}, []

    def num(key, lo, hi):
        try:
            v = float(meta[key])
            return v if math.isfinite(v) and lo <= v <= hi else None
        except (KeyError, TypeError, ValueError):
            return None

    def vec(key):
        try:
            v = json.loads(meta[key])
            if isinstance(v, list) and len(v) == 20 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                            and math.isfinite(x) for x in v):
                return [float(x) for x in v]
        except (KeyError, TypeError, ValueError):
            pass
        return None
    if isinstance(meta.get('base_checkpoint'), str):
        rec['base'] = meta['base_checkpoint']
    loras = []
    try:
        for item in json.loads(meta.get('loras_json', '[]'))[:12]:
            w = float(item['weight'])
            if isinstance(item['name'], str) and math.isfinite(w) and -2.0 <= w <= 2.0:
                loras.append((item['name'], w))
    except Exception:
        loras = []
    if not loras and meta.get('loras'):
        for part in str(meta['loras']).split('; ')[:12]:                 # older files: "name (weight=0.8000)"
            m = re.match(r'^(.*) \(weight=([-+0-9.eE]+)\)$', part.strip())
            if m:
                try:
                    w = float(m.group(2))
                    if math.isfinite(w) and -2.0 <= w <= 2.0:
                        loras.append((m.group(1), w))
                except ValueError:
                    pass
        if loras:
            notes.append('Read the LoRA list from the text field (older file).')
    if loras:
        rec['loras'] = loras
    else:
        notes.append('No LoRA list found in this file.')
    for key, k_out in (('unet_weight', 'unet_w'), ('te_weight', 'te_w')):
        v = num(key, 0.0, 2.0)
        if v is not None:
            rec[k_out] = v
    bw = vec('block_weights_json')
    if bw:
        rec['bw_text'] = ','.join(f'{w:g}' for w in bw)
    if meta.get('layer_rules_json'):
        try:
            rules = json.loads(meta['layer_rules_json'])
            rec['layer_rules_text'] = '\n'.join(f'{p} = {m:g}' for p, m in rules)
        except Exception:
            notes.append('The stored layer rules could not be read — left empty.')
    rec['final_blend'] = str(meta.get('final_blend_enabled')).lower() == 'true'
    bb = vec('blend_weights_json')
    if bb:
        rec['blend_bw_text'] = ','.join(f'{w:g}' for w in bb)
    rec['notes'] = notes
    return rec



def compare_checkpoints(session, items, prompt, negative_prompt, steps, cfg, width, height, seed, clip_skip,
                        scheduler_name, progress_cb, log_cb, cancel_token=None, perf_mode=PERF_AUTO) -> list:
    """Generate ONE image per checkpoint with the same prompt, settings and seed, one model in memory at a time
    (each is unloaded before the next loads, so the VRAM needed is that of the biggest single model).
    `items` = [(label, path), ...]. Returns [{'label', 'image', 'seed', 'error'}]; a model that fails to load
    or generate is reported and the rest still run. A cancel (guards.OperationCancelled) propagates."""
    import random
    try:
        seed = int(seed) if seed is not None and int(seed) >= 0 else random.randint(0, 2 ** 31 - 1)
    except (TypeError, ValueError):
        seed = random.randint(0, 2 ** 31 - 1)
    seed %= 2147483647
    n = max(1, len(items))
    results = []
    session.unload()
    try:
        for i, (label, path) in enumerate(items):
            if cancel_token is not None:
                cancel_token.check()
            base, span = i / n * 100.0, 100.0 / n
            log_cb(f'[{i + 1}/{n}] {label}: loading…')
            entry = {'label': label, 'image': None, 'seed': seed, 'error': None}
            try:
                session.load(str(path), scheduler_name, log_cb,
                             lambda p, b=base, s=span: progress_cb(b + s * 0.4 * min(max(p, 0), 100) / 100.0),
                             arch_key='auto', cancel_token=cancel_token, perf_mode=perf_mode)
                for kind, img, _idx, used in session.generate_stream(
                        prompt, negative_prompt, steps, cfg, width, height, seed, 1, clip_skip, scheduler_name,
                        lambda f, b=base, s=span: progress_cb(b + s * (0.4 + 0.6 * min(max(f, 0.0), 1.0))),
                        log_cb, cancel_token=cancel_token):
                    if kind == 'image':
                        entry['image'], entry['seed'] = img, used
            except guards.OperationCancelled:
                raise
            except Exception as ex:                       # one broken checkpoint must not cost the other two
                entry['error'] = f'{type(ex).__name__}: {ex}'
                log_cb(f'⚠ {label}: {entry["error"]}')
            finally:
                session.unload()                          # free the VRAM before the next model loads
            results.append(entry)
        progress_cb(100)
        ok = sum(1 for r in results if r['image'] is not None)
        log_cb(f'Compared {ok}/{n} model(s) with seed {seed}')
        return results
    finally:
        session.unload()


# ─────────────────────────────────────────────────────────────────────────
# Live-log runners: execute a long task in a background thread and yield
# incremental snapshots so a UI can stream progress instead of blocking.
#
# Both runners:
#  * acquire guards.JOB_LOCK INSIDE the worker thread, so the lock's hold
#    time equals the work's real lifetime even if the consumer (a browser
#    tab) disconnects and the outer generator is closed early;
#  * register the job's CancelToken with the lock, so such an orphaned job
#    can still be cancelled from any tab ("Cancel running job");
#  * only yield when something CHANGED (plus a slow keep-alive), draining
#    everything already queued first. Yielding an unchanged snapshot every
#    poll made Gradio re-encode the whole image gallery ~5x per second.
# ─────────────────────────────────────────────────────────────────────────
_KEEPALIVE_S = 10.0
_MAX_LOG_LINES = 3000


def _next_events(q: "queue.Queue", poll_interval: float) -> list:
    """Wait up to poll_interval for an event, then take everything queued."""
    try:
        events = [q.get(timeout=poll_interval)]
    except queue.Empty:
        return []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            return events


def run_with_live_log(target: Callable, job_name: str, poll_interval: float = 0.25, cancel_token=None):
    """target(progress_cb, log_cb) -> result. Yields dicts:
    {'logs': [...], 'progress': 0-100, 'done': bool, 'result': Any, 'error': Exception|None}
    A lock-busy rejection arrives as a normal guards.InsufficientResourceError
    in the final dict's 'error', like any other failure."""
    q: "queue.Queue" = queue.Queue()
    result_holder = {}

    def progress_cb(p):
        q.put(('progress', p))

    def log_cb(msg):
        q.put(('log', str(msg)))

    def worker():
        try:
            with guards.JOB_LOCK.acquire(job_name, cancel_token):
                result_holder['result'] = target(progress_cb, log_cb)
        except BaseException as e:   # BaseException: never leave the UI waiting forever
            result_holder['error'] = e
            q.put(('log', f'✗ {type(e).__name__}: {e}'))
        finally:
            q.put(('done', None))

    threading.Thread(target=worker, daemon=True, name=f'job:{job_name}').start()

    logs, progress_val, last_yield = [], 0, time.monotonic()
    while True:
        changed, done = False, False
        for kind, payload in _next_events(q, poll_interval):
            if kind == 'progress':
                progress_val, changed = payload, True
            elif kind == 'log':
                logs.append(payload)
                changed = True
            elif kind == 'done':
                done = True
        if len(logs) > _MAX_LOG_LINES:
            del logs[:len(logs) - _MAX_LOG_LINES]
        if done:
            yield {'logs': list(logs), 'progress': progress_val, 'done': True,
                   'result': result_holder.get('result'), 'error': result_holder.get('error')}
            return
        if changed or time.monotonic() - last_yield >= _KEEPALIVE_S:
            last_yield = time.monotonic()
            yield {'logs': list(logs), 'progress': progress_val, 'done': False,
                   'result': None, 'error': None}


def run_generation_stream(target: Callable, job_name: str, poll_interval: float = 0.2, cancel_token=None):
    """Like run_with_live_log, but for image generation: step-level progress
    and the approximate live preview fire synchronously *inside* a single
    blocking pipe() call, so the work runs in a thread and every event is
    relayed through a queue.

    target(progress_cb, log_cb, preview_cb, image_cb) -> None. Yields:
    {'logs': [...], 'progress': 0.0-1.0, 'preview': (PIL.Image, idx) | None,
     'images': [(PIL.Image, idx, seed), ...], 'done': bool, 'error': Exception | None,
     'version': int}   <- 'version' increases whenever images or preview changed,
                          so a caller can skip re-sending unchanged pictures."""
    q: "queue.Queue" = queue.Queue()
    result_holder = {}

    def progress_cb(p):
        q.put(('progress', p))

    def log_cb(msg):
        q.put(('log', str(msg)))

    def preview_cb(img, idx):
        q.put(('preview', (img, idx)))

    def image_cb(img, idx, seed):
        q.put(('image', (img, idx, seed)))

    def worker():
        try:
            with guards.JOB_LOCK.acquire(job_name, cancel_token):
                target(progress_cb, log_cb, preview_cb, image_cb)
        except BaseException as e:
            result_holder['error'] = e
            q.put(('log', f'✗ {type(e).__name__}: {e}'))
        finally:
            q.put(('done', None))

    threading.Thread(target=worker, daemon=True, name=f'job:{job_name}').start()

    logs, images = [], []
    progress_val, preview, version, last_yield = 0.0, None, 0, time.monotonic()
    while True:
        changed, done = False, False
        for kind, payload in _next_events(q, poll_interval):
            if kind == 'progress':
                progress_val, changed = payload, True
            elif kind == 'log':
                logs.append(payload)
                changed = True
            elif kind == 'preview':
                preview, changed = payload, True
                version += 1
            elif kind == 'image':
                images.append(payload)
                preview, changed = None, True   # the finished image supersedes its own preview
                version += 1
            elif kind == 'done':
                done = True
        if len(logs) > _MAX_LOG_LINES:
            del logs[:len(logs) - _MAX_LOG_LINES]
        if done:
            yield {'logs': list(logs), 'progress': progress_val, 'preview': None, 'images': list(images),
                   'done': True, 'error': result_holder.get('error'), 'version': version + 1}
            return
        if changed or time.monotonic() - last_yield >= _KEEPALIVE_S:
            last_yield = time.monotonic()
            yield {'logs': list(logs), 'progress': progress_val, 'preview': preview, 'images': list(images),
                   'done': False, 'error': None, 'version': version}
