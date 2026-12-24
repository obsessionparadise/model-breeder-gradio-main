"""
Model Breeder — the DNA progress bar (v3.5).

The same two strands the Updating window draws, as a reusable bar for the start screen and for every progress bar
inside the app. Python writes the SVG (so a bar is drawn even before any script runs); one small script then keeps
every `svg.mb-dna` on the page moving. The script reads `data-pct` from the element, so it survives Gradio replacing
the HTML on each progress update: the eased position is remembered per component, not per element.
"""
from __future__ import annotations

import itertools
import math

W, H, MID, AMP, WAVES, STEPS = 560, 56, 28, 17, 3.5, 112
_ids = itertools.count(1)


def _y(i: float, phase: float) -> float:
    k = math.sin(math.pi * i / STEPS)                       # the strands meet at both ends and open in the middle
    return MID + math.sin(i / STEPS * WAVES * 2 * math.pi + phase) * AMP * (0.35 + 0.65 * k)


def strand(phase: float, upto: float = 100.0) -> str:
    """SVG path of one strand, from the left edge to ``upto`` percent of the width."""
    last = STEPS * max(0.0, min(100.0, upto)) / 100.0
    if last <= 0:
        return ''
    points = [float(i) for i in range(int(last) + 1)]
    if last - points[-1] > 1e-6:
        points.append(last)
    return ''.join(f'{"L" if n else "M"}{W * i / STEPS:.1f} {_y(i, phase):.1f}' for n, i in enumerate(points))


def rungs() -> str:
    out = []
    for i in range(4, STEPS, 8):
        s = (_y(i, 0.0) - MID) * 0.8
        x = W * i / STEPS
        out.append(f'M{x:.1f} {MID + s:.1f}L{x:.1f} {MID - s:.1f}')
    return ''.join(out)


def bar_svg(pct: float, state: str = 'running', label: str = 'Progress') -> str:
    """One DNA bar. state: running (moving) | done | error (both still)."""
    try:
        pct = max(0.0, min(100.0, float(pct)))
    except (TypeError, ValueError):
        pct = 0.0
    gid = f'mbDna{next(_ids)}'
    stops = lambda mid: (f'<stop offset="0" class="s0"/><stop offset=".5" class="{mid}"/><stop offset="1" class="s0"/>')  # noqa: E731
    grad = lambda suffix, mid: (f'<linearGradient id="{gid}{suffix}" x1="0" y1="0" x2="{W}" y2="0" '                    # noqa: E731
                                f'gradientUnits="userSpaceOnUse">{stops(mid)}</linearGradient>')
    live = '1' if state == 'running' else '0'
    return (f'<svg class="mb-dna mb-dna-{state}" viewBox="0 0 {W} {H}" preserveAspectRatio="none" data-pct="{pct:.1f}" '
            f'data-live="{live}" role="progressbar" aria-label="{label}" aria-valuemin="0" aria-valuemax="100" '
            f'aria-valuenow="{pct:.0f}"><defs>{grad("a", "s1")}{grad("b", "s2")}</defs>'
            f'<path class="rungs" d="{rungs()}"/><path class="bg a0" d="{strand(0.0)}"/>'
            f'<path class="bg b0" d="{strand(math.pi)}"/>'
            f'<path class="a" stroke="url(#{gid}a)" d="{strand(0.0, pct)}"/>'
            f'<path class="b" stroke="url(#{gid}b)" d="{strand(math.pi, pct)}"/></svg>')


CSS = """
svg.mb-dna{display:block;width:100%;height:30px;overflow:visible;color:var(--mb-text,#0F1424)}
svg.mb-dna path{fill:none;stroke-width:2.5;stroke-linecap:round;vector-effect:non-scaling-stroke}
svg.mb-dna .bg{stroke:color-mix(in srgb,currentColor 14%,transparent)}
svg.mb-dna .rungs{stroke:color-mix(in srgb,var(--mb-accent,#4F46E5) 30%,transparent);stroke-width:1.5}
svg.mb-dna .s0{stop-color:var(--mb-accent,#4F46E5)}
svg.mb-dna .s1{stop-color:var(--mb-accent-2,#8B7BFF)}
svg.mb-dna .s2{stop-color:#22B8CF}
svg.mb-dna-done .a,svg.mb-dna-done .b{stroke:var(--mb-ok,#16A34A)}
svg.mb-dna-error .a,svg.mb-dna-error .b{stroke:var(--mb-bad,#E5484D)}
"""

_JS = r"""
(function(){
  if(window.mbDNA) return;
  var W=__W__,MID=__MID__,AMP=__AMP__,WAVES=__WAVES__,N=__STEPS__;
  var shown={}, live=document.getElementsByClassName('mb-dna');
  function calm(){
    try{ if(JSON.parse(localStorage.getItem('mb-settings-v1')||'{}').reduce_motion) return true; }catch(e){}
    return !!(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches);
  }
  function y(i,phase){ var k=Math.sin(Math.PI*i/N); return MID+Math.sin(i/N*WAVES*2*Math.PI+phase)*AMP*(0.35+0.65*k); }
  function strand(phase,upto){
    var last=N*Math.max(0,Math.min(100,upto))/100, d='', i;
    if(last<=0) return '';
    for(i=0;i<=last;i++) d+=(i?'L':'M')+(W*i/N).toFixed(1)+' '+y(i,phase).toFixed(1);
    if(last%1>1e-6) d+='L'+(W*last/N).toFixed(1)+' '+y(last,phase).toFixed(1);
    return d;
  }
  function rungs(t){ var d='',i; for(i=4;i<N;i+=8){ var x=(W*i/N).toFixed(1), s=(y(i,t)-MID)*0.8;
    d+='M'+x+' '+(MID+s).toFixed(1)+'L'+x+' '+(MID-s).toFixed(1); } return d; }
  function keyOf(svg){ var h=svg.closest?svg.closest('[id]'):null; return (svg.id||(h&&h.id)||'mb-dna'); }
  var still=calm(), checked=0;
  function draw(now){
    requestAnimationFrame(draw);
    if(!live.length) return;
    if(now-checked>1000){ still=calm(); checked=now; }
    var t=still?0:-now/420, i;
    for(i=0;i<live.length;i++){
      var svg=live[i], target=+svg.getAttribute('data-pct')||0, moving=svg.getAttribute('data-live')==='1';
      if(!svg.getClientRects().length) continue;                       // hidden tab: nothing to draw
      var key=keyOf(svg), cur=shown[key];
      if(cur===undefined||target<cur) cur=target<cur?target:0;          // a new job starts again from its own value
      cur+=(target-cur)*(still?1:0.08); if(Math.abs(target-cur)<0.05) cur=target;
      shown[key]=cur;
      if(!moving&&cur===target&&svg.__done===target) continue;          // finished bars are drawn once, then left alone
      var p=moving&&!still?t:0, kids=svg.children, j;
      for(j=0;j<kids.length;j++){
        var el=kids[j], c=el.getAttribute('class')||'';
        if(c==='rungs') el.setAttribute('d',rungs(p));
        else if(c==='bg a0') el.setAttribute('d',strand(p,100));
        else if(c==='bg b0') el.setAttribute('d',strand(p+Math.PI,100));
        else if(c==='a') el.setAttribute('d',strand(p,cur));
        else if(c==='b') el.setAttribute('d',strand(p+Math.PI,cur));
      }
      svg.__done=moving?-1:(cur===target?target:-1);
    }
  }
  window.mbDNA={strand:strand};
  requestAnimationFrame(draw);
})();
"""


def head_html() -> str:
    js = (_JS.replace('__W__', str(W)).replace('__MID__', str(MID)).replace('__AMP__', str(AMP))
          .replace('__WAVES__', str(WAVES)).replace('__STEPS__', str(STEPS)))
    return f'<style id="mb-dna-css">{CSS}</style><script id="mb-dna-js">{js}</script>'
