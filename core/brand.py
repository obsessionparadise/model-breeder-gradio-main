"""
Model Breeder — brand mark.

The DNA double helix is *generated*, not hand-drawn, so it is exactly symmetric and exactly repeatable at any size:

  * two strands follow  x = cx ± A·sin(θ)  while y advances linearly with θ (1.5 turns, so three crossings);
  * the helix is point-symmetric (turn it 180° and it is the same picture) and sits exactly in the middle of its box;
  * depth is real: between two neighbouring widest points one strand is in front, and the strand behind is cut away
    around the one in front (an SVG mask), so every crossing reads as "over / under" instead of two lines that touch;
  * base-pair rungs sit at even steps along the helix, are shortest where the strands are close and are left out where
    they would only be hidden behind the strand in front.

`dna_svg()` returns self-contained inline SVG that draws with `currentColor`. `uid` keeps mask ids unique when the mark
appears several times on one page (header, About, splash, update screen).
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import List, Tuple

VIEW = 48.0                    # viewBox is 0 0 48 48
CX = VIEW / 2
TOP, BOTTOM = 4.0, 44.0        # the helix runs between these y values (equal margins top and bottom)
AMP = 8.0                      # half the width of the helix at its widest
HALF_TURNS = 3                 # three crossings
THETA0 = math.pi / 2           # start at a widest point, so the ends are rounded, not pinched
STROKE = 3.2
GAP = 1.3                      # extra clearance cut into the strand behind
RUNGS = 10
MIN_RUNG_SIN = 0.38            # rungs closer than this to a crossing are left out (they would be hidden anyway)
SAMPLES_PER_HALF_TURN = 16
WINDOW = 0.62                  # radians of the front strand redrawn on top around each crossing


def _theta(t: float) -> float:
    return THETA0 + math.pi * HALF_TURNS * t


def _y(t: float) -> float:
    return TOP + (BOTTOM - TOP) * t


def strand_point(strand: int, t: float) -> Tuple[float, float]:
    """Point on strand 0 or 1 at helix position t in [0, 1]."""
    s = math.sin(_theta(t))
    return (CX + AMP * s if strand == 0 else CX - AMP * s, _y(t))


def depth(strand: int, t: float) -> float:
    """+1 = nearest to the viewer, -1 = farthest (strand 0 is in front where cos(theta) > 0)."""
    c = math.cos(_theta(t))
    return c if strand == 0 else -c


def _fmt(v: float) -> str:
    s = f'{v:.2f}'.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


def _smooth_path(points: List[Tuple[float, float]]) -> str:
    """Catmull-Rom spline through `points`, written as cubic Béziers (the ends are clamped)."""
    n = len(points)
    d = [f'M{_fmt(points[0][0])} {_fmt(points[0][1])}']
    for i in range(n - 1):
        p0 = points[i - 1] if i > 0 else points[i]
        p1, p2 = points[i], points[i + 1]
        p3 = points[i + 2] if i + 2 < n else p2
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d.append(f'C{_fmt(c1[0])} {_fmt(c1[1])} {_fmt(c2[0])} {_fmt(c2[1])} {_fmt(p2[0])} {_fmt(p2[1])}')
    return ''.join(d)


def strand_points(strand: int, t0: float = 0.0, t1: float = 1.0) -> List[Tuple[float, float]]:
    """Sampled points of one strand between helix positions t0 and t1."""
    n = max(2, int(round(SAMPLES_PER_HALF_TURN * HALF_TURNS * (t1 - t0))))
    return [strand_point(strand, t0 + (t1 - t0) * i / n) for i in range(n + 1)]


def crossings() -> List[dict]:
    """The crossings (where the two strands meet) and which strand is in front there:
    [{'t', 'front': 0|1}], one per half turn boundary inside the helix."""
    out = []
    for k in range(HALF_TURNS):
        theta = math.pi * (k + 1)                     # sin(theta) = 0 -> the strands meet
        t = (theta - THETA0) / (math.pi * HALF_TURNS)
        if 0.0 < t < 1.0:
            out.append({'t': t, 'front': 0 if math.cos(theta) > 0 else 1})
    return out


def windows() -> List[List[Tuple[float, float]]]:
    """For every crossing, the short stretch of the *front* strand around it (what the strand behind is cut away from)."""
    half = WINDOW / (math.pi * HALF_TURNS)             # WINDOW radians either side, as a helix-position span
    return [strand_points(c['front'], max(0.0, c['t'] - half), min(1.0, c['t'] + half)) for c in crossings()]


def rungs() -> List[dict]:
    """Base-pair rungs: {'t', 'y', 'x0', 'x1', 'w'} where w in (0, 1] is the openness (|sin theta|)."""
    out = []
    for i in range(RUNGS):
        t = (i + 0.5) / RUNGS
        s = math.sin(_theta(t))
        if abs(s) < MIN_RUNG_SIN:
            continue
        x0, y = strand_point(0, t)
        x1, _ = strand_point(1, t)
        out.append({'t': t, 'y': y, 'x0': x0, 'x1': x1, 'w': abs(s)})
    return out


@lru_cache(maxsize=64)
def dna_svg(size: int = 24, uid: str = 'a', stroke: float = STROKE, animate: bool = False, label: str = '') -> str:
    """Inline SVG of the mark. `animate` adds classes (dna-s strands, dna-r rungs) that the splash CSS draws in."""
    uid = ''.join(c for c in str(uid) if c.isalnum() or c in '-_') or 'a'
    mid = f'mbdna-{uid}'
    cut_w = stroke + 2 * GAP
    wins = windows()
    cuts = ''.join(f'<path d="{_smooth_path(w)}"/>' for w in wins)
    mask = (f'<mask id="{mid}" maskUnits="userSpaceOnUse" x="0" y="0" width="{int(VIEW)}" height="{int(VIEW)}">'
            f'<rect width="{int(VIEW)}" height="{int(VIEW)}" fill="#fff"/>'
            f'<g fill="none" stroke="#000" stroke-width="{_fmt(cut_w)}" stroke-linecap="round" stroke-linejoin="round">{cuts}</g></mask>')
    sc = ' class="dna-s"' if animate else ''
    rc = ' class="dna-r"' if animate else ''
    rung_parts = []
    for r in rungs():
        gap = 0.9
        xm = (r['x0'] + r['x1']) / 2
        sgn = 1 if r['x0'] > r['x1'] else -1
        op = _fmt(0.5 + 0.35 * r['w'])
        rung_parts.append(
            f'<path{rc} d="M{_fmt(r["x0"])} {_fmt(r["y"])}H{_fmt(xm + sgn * gap)}M{_fmt(xm - sgn * gap)} {_fmt(r["y"])}H{_fmt(r["x1"])}" '
            f'opacity="{op}" stroke-width="{_fmt(stroke * 0.5)}"/>')
    strands = ''.join(f'<path{sc} d="{_smooth_path(strand_points(s))}" pathLength="1"/>' for s in (0, 1))
    front = ''.join(f'<path d="{_smooth_path(w)}"/>' for w in wins)
    aria = f'role="img" aria-label="{label}"' if label else 'aria-hidden="true"'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(VIEW)} {int(VIEW)}" width="{size}" height="{size}" '
            f'fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" {aria}>'
            f'<defs>{mask}</defs>'
            f'<g>{"".join(rung_parts)}</g>'
            f'<g mask="url(#{mid})" stroke-width="{_fmt(stroke)}">{strands}</g>'
            f'<g stroke-width="{_fmt(stroke)}">{front}</g></svg>')


def dna_svg_js(uid: str = 'sp', animate: bool = True) -> str:
    """The mark as a JS-safe string literal body (for the head scripts)."""
    import json
    return json.dumps(dna_svg(120, uid, STROKE, animate))
