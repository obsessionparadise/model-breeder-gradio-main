"""
Model Breeder — start-up splash screen.

A full-screen overlay that is injected into the page <head> (Gradio's `launch(head=...)`), so it paints before the
interface has hydrated. It looks like the Updating window (v3.5): one bold line that starts as "Model Breeder", rolls
up through the real start-up tasks (boot.py, the live warm-up and the page's own steps) and rolls back to
"Model Breeder", above the DNA progress bar (dna.py). It is not decoration only:

  * it hides the half-built page (unstyled flash, layout jumps while Gradio hydrates) until the header is rendered
    and the fonts are ready — the rolling lines and the progress bar follow those REAL milestones;
  * the first visit waits (bounded) for the server-side warm-up (`warmup.py`: diffusers import, GPU probe) so the
    first "Load checkpoint" is not stalled — the wait ends at the cap even if the warm-up is still running;
  * it costs nothing afterwards: only opacity/transform animations (compositor-only), polling stops when it ends and
    the overlay is removed from the DOM.

Escape hatches: `?nosplash` in the URL, MODEL_BREEDER_SPLASH=0, prefers-reduced-motion (near-instant), a 10 s hard
cap, and a quicker version on later loads in the same browser tab.
"""
from __future__ import annotations

import os

# Milliseconds. Slow on purpose (the first impression), but bounded.
FIRST_MIN_MS = 2200          # shortest first-visit splash
REPEAT_MIN_MS = 600          # reload in the same tab
WARM_WAIT_CAP_MS = 5600      # longest the first visit waits for the warm-up
HARD_CAP_MS = 10000          # never longer than this, whatever happens
FADE_OUT_MS = 1100

_CSS = """
#mb-splash{--sp-bg:#F4F5F8;--sp-text:#0F1424;--sp-text2:#59617A;--sp-line:rgba(15,20,36,.12);--sp-acc:var(--mb-accent,#4F46E5);--sp-acc2:var(--mb-accent-2,#8B7BFF);--sp-track:color-mix(in srgb,var(--mb-accent,#4F46E5) 14%,transparent);
  position:fixed;inset:0;z-index:2147483000;display:grid;place-items:center;overflow:hidden;background:var(--sp-bg);
  color:var(--sp-text);font-family:Inter,"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,sans-serif;
  opacity:1;transition:opacity __FADE__ms cubic-bezier(.4,0,.2,1)}
@media (prefers-color-scheme:dark){#mb-splash{--sp-bg:#0B0D13;--sp-text:#EEF0F6;--sp-text2:#9AA3BC;--sp-line:rgba(238,240,246,.14);--sp-acc:var(--mb-accent,#6366F1);--sp-track:color-mix(in srgb,var(--mb-accent-2,#8B7BFF) 18%,transparent)}}
html.dark #mb-splash{--sp-bg:#0B0D13;--sp-text:#EEF0F6;--sp-text2:#9AA3BC;--sp-line:rgba(238,240,246,.14);--sp-acc:var(--mb-accent,#6366F1);--sp-track:color-mix(in srgb,var(--mb-accent-2,#8B7BFF) 18%,transparent)}
html.light #mb-splash{--sp-bg:#F4F5F8;--sp-text:#0F1424;--sp-text2:#59617A;--sp-line:rgba(15,20,36,.12);--sp-acc:var(--mb-accent,#4F46E5);--sp-track:color-mix(in srgb,var(--mb-accent,#4F46E5) 14%,transparent)}
html.mb-splashing{overflow:hidden!important}
#mb-splash .sp-glow{position:absolute;width:62vmax;height:62vmax;border-radius:50%;pointer-events:none;
  background:radial-gradient(circle,var(--sp-acc) 0%,transparent 62%);opacity:.16;will-change:transform}
#mb-splash .sp-glow.a{left:-22vmax;top:-26vmax;animation:mbSpDriftA 16s ease-in-out infinite alternate}
#mb-splash .sp-glow.b{right:-26vmax;bottom:-30vmax;background:radial-gradient(circle,var(--sp-acc2) 0%,transparent 62%);
  animation:mbSpDriftB 19s ease-in-out infinite alternate}
#mb-splash .sp-main{position:relative;display:flex;flex-direction:column;align-items:center;gap:22px;padding:0 24px;
  width:min(640px,100%);box-sizing:border-box;text-align:center;transition:transform __FADE__ms cubic-bezier(.4,0,.2,1)}
#mb-splash .sp-roll{position:relative;width:100%;height:68px;overflow:hidden}
#mb-splash .sp-line{position:absolute;inset:0;line-height:68px;font-size:26px;font-weight:800;letter-spacing:-.02em;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis;transition:transform .45s cubic-bezier(.22,1,.36,1),opacity .45s}
#mb-splash .sp-line.brand{font-size:clamp(34px,8vw,54px);letter-spacing:-.035em}
#mb-splash .sp-line.in{transform:translateY(100%);opacity:0}
#mb-splash .sp-line.out{transform:translateY(-100%);opacity:0}
#mb-splash .sp-barrow{width:min(560px,100%)}
#mb-splash .sp-barrow svg.mb-dna{height:56px}
#mb-splash .sp-barrow svg.mb-dna path{stroke-width:3}
#mb-splash .sp-barrow svg.mb-dna .rungs{stroke-width:1.5}
#mb-splash .sp-foot{display:flex;gap:10px;justify-content:center;font-size:13px;color:var(--sp-text2);font-variant-numeric:tabular-nums}
#mb-splash.sp-leave{opacity:0;pointer-events:none}
#mb-splash.sp-leave .sp-main{transform:scale(1.03) translateY(-6px)}
@keyframes mbSpDriftA{to{transform:translate(9vmax,7vmax) scale(1.12)}}
@keyframes mbSpDriftB{to{transform:translate(-8vmax,-6vmax) scale(1.08)}}
@media (max-width:520px){ #mb-splash .sp-line{font-size:19px} }
@media (prefers-reduced-motion:reduce){
  #mb-splash,#mb-splash *{animation:none!important;transition-duration:.15s!important}}
"""

_JS = r"""
(function(){
  try{
    var Q=new URLSearchParams(location.search);
    if(Q.has('nosplash')||window.__mbSplash)return;
    var st={};try{st=JSON.parse(localStorage.getItem('mb-settings-v1')||'{}')||{}}catch(e){}
    if(st.splash===false)return;
    window.__mbSplash=1;
    var root=document.documentElement;
    var reduce=false,seen=false;
    try{reduce=matchMedia('(prefers-reduced-motion: reduce)').matches}catch(e){}
    if(st.reduce_motion===true)reduce=true;
    try{seen=sessionStorage.getItem('mbSplashSeen')==='1'}catch(e){}
    var theme=Q.get('__theme');if(theme==='dark'||theme==='light')root.classList.add(theme);
    var MIN=reduce?250:(seen?__REPEAT__:__FIRST__);
    var WARM=(reduce||seen)?0:__WARM__;
    var HARD=__HARD__, FADE=reduce?150:(seen?500:__FADE__), HOLD=reduce?0:(seen?120:400);
    var t0=Date.now(), finished=false, step='', fontsOk=false, fontsMs=null, uiMs=null, timer=null, snap=null, inflight=false, best=4;
    var el=document.createElement('div');
    el.id='mb-splash';el.setAttribute('role','status');el.setAttribute('aria-live','polite');el.setAttribute('data-no-i18n','1');
    el.innerHTML='<div class="sp-glow a"></div><div class="sp-glow b"></div><div class="sp-main">'
      +'<div class="sp-roll"></div><div class="sp-barrow">'+__BAR__+'</div>'
      +'<div class="sp-foot"><span class="sp-pct">0%</span><span>·</span><span class="sp-ver">__VER__</span></div></div>';
    root.classList.add('mb-splashing');
    root.appendChild(el);
    var roll=el.querySelector('.sp-roll'), bar=el.querySelector('svg.mb-dna'), pctEl=el.querySelector('.sp-pct');
    el.style.transitionDuration=FADE+'ms';el.querySelector('.sp-main').style.transitionDuration=FADE+'ms';
    var BRAND='Model Breeder', LINE=reduce?0:520, queue=[], rolling=null, onQuiet=null, said={};
    function T(s){
      try{var L=window.mbI18n;if(L&&L.get&&L.get()!=='en'){var v=L.lookup(s);if(v)return v}}catch(e){}
      return s;
    }
    function allRows(){
      var rows=[];
      if(snap&&snap.steps)rows=snap.steps.slice();
      rows.push({id:'c-fonts',label:'Loading fonts and styles',state:fontsOk?'done':'run',ms:fontsMs});
      var chips=!!document.querySelector('.gradio-container .mb-chips');
      if(chips&&uiMs==null)uiMs=Date.now()-t0;
      rows.push({id:'c-ui',label:'Drawing the interface',state:chips?'done':(fontsOk||rows.length>2?'run':'wait'),ms:uiMs});
      return rows;
    }
    function setBar(pct){
      pct=Math.max(best,Math.min(100,pct));best=pct;
      if(bar){bar.setAttribute('data-pct',pct.toFixed(1));bar.setAttribute('aria-valuenow',Math.round(pct))}
      pctEl.textContent=Math.round(pct)+'%';
    }
    // One bold line that rolls upward; every line stays long enough to be read.
    function show(text){
      [].forEach.call(roll.children,function(o){o.classList.remove('in');o.classList.add('out');setTimeout(function(){if(o.parentNode)o.parentNode.removeChild(o)},480)});
      var line=document.createElement('div');line.className='sp-line in'+(text===BRAND?' brand':'');line.textContent=text;roll.appendChild(line);
      void line.offsetWidth;line.classList.remove('in');
    }
    function next(){
      if(!queue.length){rolling=null;var f=onQuiet;onQuiet=null;if(f)f();return}
      var text=queue.shift();show(text);rolling=setTimeout(next,text===BRAND?LINE+250:LINE);
    }
    function say(text){queue.push(text);if(!rolling)next()}
    function task(r){
      if(said[r.id]||seen||reduce||r.state==='wait'||r.state==='skip')return;
      said[r.id]=1;say(T(r.label)+'…');
    }
    function render(){
      var rows=allRows(),fin=0,warming=false,grp={boot:[0,0],warm:[0,0],page:[0,0]};
      rows.forEach(function(r){
        task(r);
        var g=/^c-/.test(r.id)?'page':(/^warm/.test(r.id)?'warm':'boot'),isDone=(r.state==='done'||r.state==='skip'||r.state==='fail');
        grp[g][1]++;if(isDone){grp[g][0]++;fin++}
        if(g==='warm'&&(r.state==='run'||r.state==='wait'))warming=true;
      });
      // Real progress: the steps the app finished before it could even show this page, the warm-up, and this page's own work.
      var W={boot:30,warm:30,page:40},tot=0,got=0;
      Object.keys(grp).forEach(function(k){ if(!grp[k][1])return; tot+=W[k]; got+=W[k]*grp[k][0]/grp[k][1]; });
      var chips=document.querySelector('.gradio-container .mb-chips');
      if(!snap&&chips&&/Warming up/i.test(chips.textContent||''))warming=true;
      setBar(tot?100*got/tot:0);
      return {warming:warming,ui:!!chips,all:fin===rows.length};
    }
    function pull(){
      if(inflight||finished)return;inflight=true;
      var base='';try{base=((window.gradio_config&&window.gradio_config.root)||'').replace(/\/$/,'')}catch(e){}
      fetch(base+'/mb-boot/status',{credentials:'same-origin',cache:'no-store'}).then(function(r){return r.ok?r.json():null})
        .then(function(j){if(j&&j.steps)snap=j},function(){}).then(function(){inflight=false},function(){inflight=false});
    }
    function leave(){
      el.classList.add('sp-leave');
      setTimeout(function(){
        try{el.remove()}catch(e){}
        root.classList.remove('mb-splashing');
        try{sessionStorage.setItem('mbSplashSeen','1')}catch(e){}
      },FADE+80);
    }
    function finish(){
      if(finished)return;finished=true;clearInterval(timer);
      try{render()}catch(e){}
      setBar(100);
      var late=Date.now()-t0>=HARD, gone=false;
      function go(){if(gone)return;gone=true;setTimeout(leave,late?0:HOLD)}
      // Roll back to the name before leaving; tasks still waiting their turn are dropped to the newest one.
      if(queue.length>1)queue=queue.slice(-1);
      if(seen||reduce){go();return}
      onQuiet=go;say(BRAND);
      setTimeout(go,late?0:1900);
    }
    try{(document.fonts&&document.fonts.ready?document.fonts.ready:Promise.resolve()).then(function(){fontsOk=true;fontsMs=Date.now()-t0},function(){fontsOk=true;fontsMs=Date.now()-t0})}
    catch(e){fontsOk=true;fontsMs=0}
    setTimeout(finish,HARD);
    pull();var puller=setInterval(function(){if(finished)clearInterval(puller);else pull()},400);
    say(BRAND);
    timer=setInterval(function(){
      if(finished)return;
      var age=Date.now()-t0,s=render();
      if(!s.ui||!fontsOk)return;
      if(s.warming&&age<WARM)return;
      if(age>=MIN)finish();
    },140);
  }catch(e){
    try{document.getElementById('mb-splash').remove();document.documentElement.classList.remove('mb-splashing')}catch(_){}
  }
})();
"""


def enabled(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get('MODEL_BREEDER_SPLASH', '1')).strip().lower() not in ('0', 'false', 'no', 'off')


def head_html(environ=None) -> str:
    """The <style> + <script> block for Gradio's `head=` ('' when disabled)."""
    if not enabled(environ):
        return ''
    import json
    import dna
    try:
        from dialogs import APP_VERSION
    except Exception:                                  # pragma: no cover - dialogs is part of the package
        APP_VERSION = ''
    js = (_JS.replace('__BAR__', json.dumps(dna.bar_svg(4, label='Starting Model Breeder')).replace('</', '<\\/'))
          .replace('__VER__', 'v' + APP_VERSION if APP_VERSION else '').replace('__FIRST__', str(FIRST_MIN_MS)).replace('__REPEAT__', str(REPEAT_MIN_MS))
          .replace('__WARM__', str(WARM_WAIT_CAP_MS)).replace('__HARD__', str(HARD_CAP_MS))
          .replace('__FADE__', str(FADE_OUT_MS)))
    css = _CSS.replace('__FADE__', str(FADE_OUT_MS))
    return f'<style id="mb-splash-css">{css}</style><script id="mb-splash-js">{js}</script>'
