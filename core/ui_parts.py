"""
Model Breeder — small, pure HTML renderers used by the UI
==========================================================
Everything here returns an HTML string and has no Gradio dependency, so it can
be unit-tested and reused. All user-controlled text (file names, log lines)
is escaped. Styling lives in theme.py (classes prefixed `mb-`).
"""
from __future__ import annotations

import html
import math
import re

import dna
import time
from typing import Iterable, Optional

import brand
import devicecare
import guards
import warmup

_esc = html.escape


# ─────────────────────────────────────────────────────────────────────────
# Progress
# ─────────────────────────────────────────────────────────────────────────
def last_meaningful_line(log: str, max_len: int = 140) -> str:
    """The last non-empty log line, trimmed — used as the progress caption."""
    for line in reversed((log or '').splitlines()):
        line = line.strip()
        if line:
            return line if len(line) <= max_len else line[: max_len - 1] + '…'
    return ''


def progress_html(pct: float, label: str = '', state: str = 'idle', bar: bool = True) -> str:
    """state: idle | running | done | error | notice. Idle renders nothing. bar=False gives the caption only
    (the Generate tab shows its progress as a number over the preview instead)."""
    if state == 'idle' and not label:
        return ''
    try:
        pct = max(0.0, min(100.0, float(pct)))
    except (TypeError, ValueError):
        pct = 0.0
    if state == 'done':
        pct = 100.0
    icon = {'running': '', 'done': '✓ ', 'error': '✕ ', 'notice': '! '}.get(state, '')
    label = re.sub(r'^[✓✕✗⚠⏹!\s]+', '', label or '')   # the state icon is added above; avoid doubling it
    show_bar = bar and state in ('running', 'done', 'error')
    pct_txt = f'{pct:.0f}%' if (state == 'running' and bar) else ''
    bar = dna.bar_svg(pct, state) if show_bar else ''
    return (f'<div class="mb-prog mb-prog-{state}" role="status" aria-live="polite">'
            f'<div class="mb-prog-row"><span class="mb-prog-label">{icon}{_esc(label)}</span>'
            f'<span class="mb-prog-pct">{pct_txt}</span></div>{bar}</div>')


def gen_stage_html(pct, preview_b64: str = '', width: int = 512, height: int = 512) -> str:
    """The Generate tab's live stage (v2.3): the in-progress picture, heavily blurred and gently drifting, with
    the percentage large in the middle — and no progress bar. ``preview_b64`` is a small JPEG (base64) of the
    latest approximate preview, or '' before the first one exists (soft coloured clouds are shown instead).
    Its root carries ``mb-prog-running`` so the Stop button and the App-lock 'busy' check still see a running job.
    The CSS animations use a negative delay taken from the clock, so they carry on smoothly when the server
    replaces this HTML with a new percentage."""
    try:
        pct = max(0, min(100, int(float(pct))))
    except (TypeError, ValueError):
        pct = 0
    try:
        w, h = max(64, int(width)), max(64, int(height))
    except (TypeError, ValueError):
        w = h = 512
    ratio = max(0.25, min(4.0, w / h))
    now = time.time()
    d = lambda period: f'-{now % period:.2f}s'          # noqa: E731
    bg = ''
    if preview_b64 and re.fullmatch(r'[A-Za-z0-9+/=]+', preview_b64):
        bg = (f'<div class="mb-stage-img" style="background-image:url(data:image/jpeg;base64,{preview_b64});'
              f'animation-delay:{d(9)}"></div>')
    clouds = (f'<div class="mb-stage-cloud c1" style="animation-delay:{d(11)}"></div>'
              f'<div class="mb-stage-cloud c2" style="animation-delay:{d(13)}"></div>')
    return (f'<div class="mb-stage mb-prog-running" role="img" aria-label="Generating image, {pct} percent" '
            f'style="width:min(100%,calc(min(62vh,640px)*{ratio:.4f}));aspect-ratio:{w}/{h}">'
            f'{clouds}{bg}<div class="mb-stage-sheen" style="animation-delay:{d(2.6)}"></div>'
            f'<div class="mb-stage-pct" aria-hidden="true"><div class="mb-stage-num"><b>{pct}</b><i>%</i></div></div></div>')


# ─────────────────────────────────────────────────────────────────────────
# Header status chips (refreshed by a timer)
# ─────────────────────────────────────────────────────────────────────────
def _chip(text: str, kind: str = '', title: str = '', key: str = '') -> str:
    # `key` lets the Settings page hide a chip with pure CSS ([data-chip="ram"]) — no server round-trip.
    t = f' title="{_esc(title)}"' if title else ''
    k = f' data-chip="{key}"' if key else ''
    dot = f'<i class="mb-dot mb-dot-{kind}"></i>' if kind else ''
    return f'<span class="mb-chip"{k}{t}>{dot}{_esc(text)}</span>'


def _fmt_elapsed(sec: float) -> str:
    sec = int(sec)
    return f'{sec}s' if sec < 60 else f'{sec // 60}m {sec % 60:02d}s'


def status_chips_html() -> str:
    chips = []
    lock = guards.JOB_LOCK
    if lock.busy:
        label = f'Working · {lock.holder or "job"}'
        el = lock.elapsed
        if el is not None and el >= 5:
            label += f' · {_fmt_elapsed(el)}'
        pending = lock.cancel_pending_seconds()
        if pending is not None and pending >= 6:
            chips.append(_chip('Not responding to Stop — press Stop again to force', 'error',
                               'Forcing frees the app; the stuck task is abandoned', 'status'))
        elif pending is not None:
            chips.append(_chip('Stopping…', 'warn', key='status'))
        chips.insert(0, _chip(label, 'busy', key='status'))
    else:
        chips.append(_chip('Ready', 'ok', key='status'))
    if warmup.is_warming():
        chips.append(_chip('Warming up…', 'busy', 'Preloading the image-generation libraries in the background — '
                                                  'merging works meanwhile', 'warm'))
    ram_a, ram_t = guards.available_ram_bytes(), guards.total_ram_bytes()
    if ram_a is not None and ram_t:
        low = ram_a < 1.5e9
        chips.append(_chip(f'RAM {ram_a / 1e9:.1f} / {ram_t / 1e9:.0f} GB free', 'warn' if low else '',
                           'Free system memory', 'ram'))
    cpu = guards.cpu_percent()
    if cpu is not None:
        chips.append(_chip(f'CPU {cpu:.0f}%', 'warn' if cpu >= 95 else '', 'System-wide CPU load', 'cpu'))
    gpu = guards.gpu_status()
    if gpu:
        gpu = dict(gpu, name=str(gpu['name']).replace('NVIDIA GeForce ', '').replace('NVIDIA ', '').replace('GeForce ', ''))
        text = gpu['name'] if gpu.get('total') is None else f"{gpu['name']} · {gpu['free'] / 1e9:.1f} / {gpu['total'] / 1e9:.0f} GB"
        chips.append(_chip(text, '', 'Free / total VRAM', 'vram'))
        if gpu.get('util') is not None:
            chips.append(_chip(f"GPU {gpu['util']}%", '', 'GPU load', 'gpu'))
    else:
        chips.append(_chip('CPU mode', 'warn', 'No CUDA GPU detected — generation will be slow; merging is unaffected', 'vram'))
    chips.extend(_disk_chips(lock.busy))
    return f'<div class="mb-chips">{"".join(chips)}</div>'


def _disk_chips(busy: bool) -> list:
    """Device Care's header chips: this app's live disk write/read speed (while busy or active) and the low-RAM warning."""
    out = []
    care = devicecare.CARE
    try:
        live = care.live()
        if live is not None:
            w, r = live['w_bps'] / 1e6, live['r_bps'] / 1e6
            if busy or w >= 1 or r >= 1:
                tip = ('Disk data written (W) and read (R) by this app per second, as counted by the operating system '
                       '(includes data still in its cache). Open Settings → Device Care for details.')
                if care.paced():
                    tip += f' Model writes are paced at {care.pace_bps() / 1e6:.0f} MB/s.'
                out.append(_chip(f'Disk W {w:.0f} · R {r:.0f} MB/s', 'warn' if care.over_budget() else '', tip, 'disk'))
        if busy and care.ram_low():
            out.append(_chip('Low RAM — may spill to the SSD', 'warn',
                             'Free memory is nearly gone; the operating system will write memory to the page file on your drive. '
                             'Close other programs or use smaller models.', 'disk'))
    except Exception:
        pass
    return out


def brand_html(data_dir: str = '') -> str:
    return (
        '<div class="mb-brand">'
        f'<div class="mb-logo" aria-hidden="true">{brand.dna_svg(26, "hd")}</div>'
        '<div class="mb-brand-text"><div class="mb-brand-name">Model Breeder</div>'
        f'<div class="mb-brand-sub" title="{_esc(data_dir)}">Merge · Bake · Generate</div></div></div>'
    )


# ─────────────────────────────────────────────────────────────────────────
# Cards / notices
# ─────────────────────────────────────────────────────────────────────────
def card_title_html(title: str, subtitle: str = '') -> str:
    sub = f'<div class="mb-card-sub">{_esc(subtitle)}</div>' if subtitle else ''
    return f'<div class="mb-card-head"><div class="mb-card-title">{_esc(title)}</div>{sub}</div>'


def notice_html(text: str, kind: str = 'info') -> str:
    if not text:
        return ''
    return f'<div class="mb-notice mb-notice-{kind}">{text}</div>'      # text is trusted/static markup


def empty_models_notice(n_ckpt: int, n_lora: int = None, n_vae: int = None, need: str = 'checkpoint') -> str:
    if n_ckpt:
        return ''
    return notice_html('<b>No checkpoints yet.</b> Open the <b>Library</b> tab and drop your '
                       '<code>.safetensors</code> files in — they are sorted automatically.', 'info')


# ─────────────────────────────────────────────────────────────────────────
# Merge-method help
# ─────────────────────────────────────────────────────────────────────────
METHOD_HELP = {
    0: 'Blends A and B: <b>A×(1−α) + B×α</b>. The classic merge — start here.',
    1: 'Adds what B learned beyond its base C onto A: <b>A + (B−C)×α</b>. Needs Model C (B’s base).',
    2: 'Like Weighted Sum, but the blend follows a smooth S-curve across the network blocks.',
    3: 'Spherical interpolation. Preserves weight magnitude; good for very different models.',
    4: 'Two steps: A and B are blended by <b>α</b>, then the result is mixed with C by <b>β</b>. Needs Model C.',
    5: 'Three-way blend <b>A : B : C = (1−α−β) : α : β</b>. Needs Model C.',
    6: 'Drop-and-rescale. Designed to bridge models with different bases; <b>β</b> is the drop rate.',
    7: 'DARE plus CLIP-aware masking. <b>β</b> is the drop rate.',
    8: 'TIES with A as the base: each model\u2019s change from A is trimmed to its biggest entries (<b>β</b> = fraction of '
       'the smallest changes dropped, try 0.5\u20130.8), then conflicting directions are resolved. Add Model C to combine '
       'two fine-tunes of A with less interference; <b>α</b> scales the combined change.',
}


def method_help_html(mode: int) -> str:
    return f'<div class="mb-help">{METHOD_HELP.get(mode, "")}</div>'


# ─────────────────────────────────────────────────────────────────────────
# Block-weight bar chart
# ─────────────────────────────────────────────────────────────────────────
_BW_LABELS = ['BASE'] + [f'IN{i:02d}' for i in range(9)] + ['MID'] + [f'OUT{i:02d}' for i in range(9)]


def block_weights_html(vec: Optional[Iterable[float]], error: str = '') -> str:
    """A small bar chart of the 20 per-block weights, so a vector can be judged at a glance."""
    if error:
        return f'<div class="mb-bw mb-bw-error">{_esc(error)}</div>'
    if vec is None:
        return ''
    vals = [float(v) for v in vec][:20]
    if len(vals) != 20:
        return ''
    scale = max(1.0, max(abs(v) for v in vals))
    cols = []
    for lbl, v in zip(_BW_LABELS, vals):
        h = 0 if not math.isfinite(v) else abs(v) / scale * 100
        neg = ' mb-bw-neg' if v < 0 else ''
        cols.append(f'<div class="mb-bw-col" title="{lbl}: {v:g}"><div class="mb-bw-bar{neg}" '
                    f'style="height:{max(h, 3):.0f}%"></div></div>')
    groups = ('<div class="mb-bw-axis"><span style="flex:1">BASE</span><span style="flex:9">INPUT</span>'
              '<span style="flex:1">MID</span><span style="flex:9">OUTPUT</span></div>')
    return f'<div class="mb-bw"><div class="mb-bw-chart">{"".join(cols)}</div>{groups}</div>'


def difference_map_html(blocks, suggestion=None, error: str = '') -> str:
    """Bar chart of how much Model B differs from Model A per block (taller = more different), with the
    suggested block weights below. `blocks` comes from engine.analyze_difference()."""
    if error:
        return f'<div class="mb-bw mb-bw-error">{_esc(error)}</div>'
    if not blocks:
        return ''
    have = [b for b in blocks if b]
    if not have:
        return '<div class="mb-bw mb-bw-error">No comparable blocks were found — are these the same architecture?</div>'
    top = max(b['rel'] for b in have) or 1.0
    cols = []
    for lbl, b in zip(_BW_LABELS, blocks):
        if not b:
            cols.append(f'<div class="mb-bw-col" title="{lbl}: not in these models"><div class="mb-bw-bar" '
                        f'style="height:3%;opacity:.25"></div></div>')
            continue
        h = max(3, b['rel'] / top * 100)
        tip = f"{lbl}: {b['rel'] * 100:.0f}% changed · similarity {b['cos']:.2f}"
        cols.append(f'<div class="mb-bw-col" title="{_esc(tip)}"><div class="mb-bw-bar" style="height:{h:.0f}%"></div></div>')
    axis = ('<div class="mb-bw-axis"><span style="flex:1">BASE</span><span style="flex:9">INPUT</span>'
            '<span style="flex:1">MID</span><span style="flex:9">OUTPUT</span></div>')
    worst = sorted(have, key=lambda b: -b['rel'])[:3]
    summary = ('Most different: ' + ', '.join(f"<b>{_esc(b['name'])}</b> ({b['rel'] * 100:.0f}%)" for b in worst)
               + '. Hover a bar for details.')
    out = ['<div class="mb-dm-title">How different are A and B? <span>taller = more different</span></div>',
           f'<div class="mb-bw"><div class="mb-bw-chart">{"".join(cols)}</div>{axis}</div>',
           f'<div class="mb-muted" style="margin-top:6px">{summary}</div>']
    if suggestion:
        out.append('<div class="mb-dm-title" style="margin-top:14px">Suggested block weights '
                   '<span>conflicting blocks lean toward A</span></div>')
        out.append(block_weights_html(suggestion))
    return '<div class="mb-dm">' + ''.join(out) + '</div>'


# ─────────────────────────────────────────────────────────────────────────
# LoRA quality tools
# ─────────────────────────────────────────────────────────────────────────
_LEVEL_TEXT = {'ok': 'Gentle', 'strong': 'Strong', 'overcooked': 'Very strong'}


def level_badge_html(level: str) -> str:
    return f'<span class="mb-badge mb-badge-{level if level in _LEVEL_TEXT else "ok"}">{_LEVEL_TEXT.get(level, "")}</span>'


def _rel_chart(rels, top, label_fmt) -> str:
    """Bars for 20 optional relative-change values on a shared scale `top`."""
    cols = []
    for lbl, r in zip(_BW_LABELS, rels):
        if r is None:
            cols.append(f'<div class="mb-bw-col" title="{lbl}: not touched"><div class="mb-bw-bar" '
                        f'style="height:3%;opacity:.25"></div></div>')
            continue
        h = max(3, r / top * 100) if top > 0 else 3
        cols.append(f'<div class="mb-bw-col" title="{_esc(label_fmt(lbl, r))}"><div class="mb-bw-bar" '
                    f'style="height:{h:.0f}%"></div></div>')
    axis = ('<div class="mb-bw-axis"><span style="flex:1">BASE</span><span style="flex:9">INPUT</span>'
            '<span style="flex:1">MID</span><span style="flex:9">OUTPUT</span></div>')
    return f'<div class="mb-bw"><div class="mb-bw-chart">{"".join(cols)}</div>{axis}</div>'


def lora_report_html(report, findings=None, error: str = '') -> str:
    """One card per analysed LoRA (impact per block, rank / alpha, how many modules matched), then stack findings.
    `report` is engine.analyze_loras(); `findings` is engine.stack_findings(report)."""
    if error:
        return f'<div class="mb-bw mb-bw-error">{_esc(error)}</div>'
    if not report or not report.get('loras'):
        return ''
    loras = report['loras']
    top = max((b['rel'] for l in loras for b in l['blocks'] if b), default=0.0)
    cards = []
    for l in loras:
        kinds = ' · '.join(f'{n} {k.upper() if k != "lora" else "LoRA"}' for k, n in l['kinds'].items() if n)
        bits = [kinds or 'no supported modules']
        if l['rank_min'] is not None:
            bits.append(f"rank {l['rank_min']}" if l['rank_min'] == l['rank_max'] else f"rank {l['rank_min']}–{l['rank_max']}")
        if l['alpha_over_rank'] is not None:
            bits.append(f"alpha/rank {l['alpha_over_rank']:g}")
        bits.append(f"{l['mapped']} module(s) matched" + (f", {l['skipped']} unmatched" if l['skipped'] else ''))
        if l['dora']:
            bits.append(f"{l['dora']} DoRA (magnitude part not applied)")
        head = (f'<div class="mb-lora-head"><b>{_esc(l["name"])}</b>'
                f'{level_badge_html(engine_level(l["rel_total"]))}'
                f'<span class="mb-muted">changes {l["rel_total"] * 100:.1f}% of the weights it touches at weight 1.0</span></div>')
        if l['mapped'] == 0:
            body = ('<div class="mb-bw mb-bw-error">No layer of this LoRA matched the checkpoint — it is probably for a '
                    'different base model (SD1.5 vs SDXL).</div>')
        else:
            rels = [b['rel'] if b else None for b in l['blocks']]
            worst = sorted((b for b in l['blocks'] if b), key=lambda b: -b['rel'])[:3]
            body = (_rel_chart(rels, top, lambda lbl, r: f'{lbl}: {r * 100:.1f}% change at weight 1.0')
                    + '<div class="mb-muted" style="margin-top:6px">Acts most in: '
                    + ', '.join(f"<b>{_esc(b['name'])}</b> ({b['rel'] * 100:.1f}%)" for b in worst) + '.</div>')
        cards.append(f'<div class="mb-lora">{head}<div class="mb-muted">{_esc(" · ".join(bits))}</div>{body}</div>')
    out = ['<div class="mb-dm-title">What each LoRA changes <span>taller = stronger effect in that block</span></div>',
           *cards]
    if findings:
        icon = {'clash': '⚠', 'reinforce': '↑', 'info': '✓'}
        out.append('<div class="mb-dm-title" style="margin-top:12px">Stack check</div>')
        out.append('<ul class="mb-finds">' + ''.join(
            f'<li class="mb-find-{k}"><i>{icon.get(k, "•")}</i> {_esc(t)}</li>' for k, t in findings) + '</ul>')
    return '<div class="mb-dm">' + ''.join(out) + '</div>'


def engine_level(rel: float) -> str:
    import engine
    return engine.lora_level(rel)


def lora_prediction_html(pred, advice_mult: float = 1.0, note: str = '') -> str:
    """The predicted effect of the CURRENT weights / block weights (engine.predict_bake)."""
    if note:
        return f'<div class="mb-muted">{_esc(note)}</div>'
    if not pred:
        return ''
    rels = pred['blocks']
    top = max((r for r in rels if r is not None), default=0.0)
    msg = f"Touched weights change by about <b>{pred['rel_total'] * 100:.1f}%</b> {level_badge_html(pred['level'])}"
    if pred['level'] != 'ok' and advice_mult < 1.0:
        msg += (f'<div class="mb-muted" style="margin-top:4px">To bring this to a comfortable level, multiply every LoRA '
                f'weight by about <b>×{advice_mult:g}</b> — or press “Suggest strength”.</div>')
    return ('<div class="mb-dm"><div class="mb-dm-title">Predicted result with your settings '
            '<span>updates as you move the sliders</span></div>'
            + _rel_chart(rels, top, lambda lbl, r: f'{lbl}: {r * 100:.1f}% change')
            + f'<div style="margin-top:6px">{msg}</div></div>')


def lora_check_html(chk, error: str = '') -> str:
    """Post-bake overcook check (engine.lora_bake_check)."""
    if error:
        return f'<div class="mb-bw mb-bw-error">{_esc(error)}</div>'
    if not chk:
        return '<div class="mb-muted">Bake a LoRA to see how far it moved the checkpoint.</div>'
    rels = [b['rel'] if b else None for b in chk['blocks']]
    top = max((r for r in rels if r is not None), default=0.0)
    head = (f"{level_badge_html(chk['level'])} The bake moved the weights it touched by "
            f"<b>{chk['rel_total'] * 100:.1f}%</b> across {chk['changed']} tensor(s).")
    adv = f'<div class="mb-bw mb-bw-error" style="margin-top:8px">{_esc(chk["advice"])}</div>' if chk.get('advice') else \
        '<div class="mb-muted" style="margin-top:6px">No sign of burning: no non-finite or saturated values.</div>'
    return ('<div class="mb-dm"><div class="mb-dm-title">Bake check <span>change per block</span></div>'
            + _rel_chart(rels, top, lambda lbl, r: f'{lbl}: {r * 100:.1f}% change')
            + f'<div style="margin-top:6px">{head}</div>{adv}</div>')


# ─────────────────────────────────────────────────────────────────────────
# Library
# ─────────────────────────────────────────────────────────────────────────
def fmt_size(nbytes: int) -> str:
    mb = nbytes / 1e6
    return f'{mb / 1000:.2f} GB' if mb >= 1000 else f'{mb:.0f} MB' if mb >= 10 else f'{mb:.1f} MB'


def library_html(sections: list) -> str:
    """sections: [(title, empty_hint, [(name, size_bytes), ...], total?), ...]
    `total` (optional) is the true count when the row list was truncated."""
    out = []
    for sec in sections:
        title, hint, rows = sec[0], sec[1], sec[2]
        total = sec[3] if len(sec) > 3 else len(rows)
        area = sec[4] if len(sec) > 4 else None

        def _bin(name):
            if not area:
                return ''
            return (f'<button type="button" class="mb-file-del" data-item="{_esc(area + "|" + name)}" '
                    f'title="Delete {_esc(name)}" aria-label="Delete {_esc(name)}"></button>')
        count = f'<span class="mb-count">{total}</span>'
        if rows:
            body = ''.join(f'<div class="mb-file"><span class="mb-file-name" title="{_esc(n)}">{_esc(n)}</span>'
                           f'<span class="mb-file-size">{fmt_size(s)}</span>{_bin(n)}</div>' for n, s in rows)
            if total > len(rows):
                body += f'<div class="mb-file-empty">…and {total - len(rows)} more (newest shown)</div>'
        else:
            body = f'<div class="mb-file-empty">{_esc(hint)}</div>'
        out.append(f'<div class="mb-lib-sec"><div class="mb-lib-head"><span>{_esc(title)}</span>{count}</div>{body}</div>')
    return f'<div class="mb-lib">{"".join(out)}</div>'


def pill_list_html(title: str, names: list, hint: str) -> str:
    if names:
        pills = ''.join(f'<span class="mb-pill">{_esc(n)}</span>' for n in names)
    else:
        pills = f'<span class="mb-file-empty">{_esc(hint)}</span>'
    return (f'<div class="mb-lib-sec"><div class="mb-lib-head"><span>{_esc(title)}</span>'
            f'<span class="mb-count">{len(names)}</span></div><div class="mb-pills">{pills}</div></div>')


def model_status_html(text: str = '', kind: str = 'idle') -> str:
    """The 'loaded model' pill in the generator."""
    if kind == 'idle' or not text:
        return '<div class="mb-model mb-model-idle"><i class="mb-dot"></i><span>No model loaded</span></div>'
    cls = {'ok': 'mb-model-ok', 'busy': 'mb-model-busy', 'error': 'mb-model-error'}.get(kind, '')
    return f'<div class="mb-model {cls}"><i class="mb-dot mb-dot-{kind}"></i><span>{_esc(text)}</span></div>'


_TB_RE = re.compile(r'(Traceback \(most recent call last\)|✗)')


def classify_log(log: str) -> str:
    """'error' | 'ok' | 'info' from a job log (used to colour the caption)."""
    if not log:
        return 'info'
    last = last_meaningful_line(log)
    if _TB_RE.search(log) or last.startswith(('✗', '⚠', '⏹')):
        return 'error'
    return 'ok' if last.startswith('✓') else 'info'
