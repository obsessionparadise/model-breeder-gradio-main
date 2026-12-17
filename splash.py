"""
Model Breeder — start-up splash screen.

A full-screen overlay that is injected into the page <head> (Gradio's `launch(head=...)`), so it paints before the
interface has hydrated. It is not decoration only:

  * it hides the half-built page (unstyled flash, layout jumps while Gradio hydrates) until the header is rendered
    and the fonts are ready — the step labels and the progress bar follow those REAL milestones;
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
#mb-splash{--sp-bg:#F4F5F8;--sp-text:#0F1424;--sp-text2:#59617A;--sp-acc:var(--mb-accent,#4F46E5);--sp-acc2:var(--mb-accent-2,#8B7BFF);--sp-track:color-mix(in srgb,var(--mb-accent,#4F46E5) 14%,transparent);
  position:fixed;inset:0;z-index:2147483000;display:grid;place-items:center;overflow:hidden;background:var(--sp-bg);
  color:var(--sp-text);font-family:Inter,"Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,sans-serif;
  opacity:1;transition:opacity __FADE__ms cubic-bezier(.4,0,.2,1)}
@media (prefers-color-scheme:dark){#mb-splash{--sp-bg:#0B0D13;--sp-text:#EEF0F6;--sp-text2:#9AA3BC;--sp-acc:var(--mb-accent,#6366F1);--sp-track:color-mix(in srgb,var(--mb-accent-2,#8B7BFF) 18%,transparent)}}
html.dark #mb-splash{--sp-bg:#0B0D13;--sp-text:#EEF0F6;--sp-text2:#9AA3BC;--sp-acc:var(--mb-accent,#6366F1);--sp-track:color-mix(in srgb,var(--mb-accent-2,#8B7BFF) 18%,transparent)}
html.light #mb-splash{--sp-bg:#F4F5F8;--sp-text:#0F1424;--sp-text2:#59617A;--sp-acc:var(--mb-accent,#4F46E5);--sp-track:color-mix(in srgb,var(--mb-accent,#4F46E5) 14%,transparent)}
html.mb-splashing{overflow:hidden!important}
#mb-splash .sp-glow{position:absolute;width:62vmax;height:62vmax;border-radius:50%;pointer-events:none;
  background:radial-gradient(circle,var(--sp-acc) 0%,transparent 62%);opacity:.16;will-change:transform}
#mb-splash .sp-glow.a{left:-22vmax;top:-26vmax;animation:mbSpDriftA 16s ease-in-out infinite alternate}
#mb-splash .sp-glow.b{right:-26vmax;bottom:-30vmax;background:radial-gradient(circle,var(--sp-acc2) 0%,transparent 62%);
  animation:mbSpDriftB 19s ease-in-out infinite alternate}
#mb-splash .sp-center{position:relative;display:flex;flex-direction:column;align-items:center;gap:0;padding:0 24px;text-align:center;
  transition:transform __FADE__ms cubic-bezier(.4,0,.2,1)}
#mb-splash .sp-logo{position:relative;width:84px;height:84px;border-radius:24px;display:grid;place-items:center;color:#fff;
  background:linear-gradient(135deg,var(--sp-acc),var(--sp-acc2));box-shadow:0 18px 50px -12px var(--sp-acc);
  opacity:0;animation:mbSpIn 1s .15s cubic-bezier(.22,.61,.36,1) forwards,mbSpFloat 5s 1.2s ease-in-out infinite}
#mb-splash .sp-logo svg{width:44px;height:44px;overflow:visible}
#mb-splash .sp-logo path{stroke-dasharray:1;stroke-dashoffset:1;animation:mbSpDraw 2.2s .5s cubic-bezier(.45,0,.2,1) forwards}
#mb-splash .sp-logo path:nth-child(2){animation-delay:.8s}
#mb-splash .sp-logo path:nth-child(n+3){stroke-dasharray:none;stroke-dashoffset:0;opacity:0;animation:mbSpIn 1s 2s forwards}
#mb-splash .sp-ring{position:absolute;inset:-2px;border-radius:26px;border:2px solid var(--sp-acc2);opacity:0;
  animation:mbSpRing 3s 1.4s ease-out infinite}
#mb-splash .sp-ring.r2{animation-delay:2.9s}
#mb-splash .sp-name{margin-top:30px;font-size:30px;font-weight:700;letter-spacing:-.03em;opacity:0;
  animation:mbSpIn 1s .55s cubic-bezier(.22,.61,.36,1) forwards}
#mb-splash .sp-sub{margin-top:6px;font-size:13.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--sp-text2);opacity:0;
  animation:mbSpIn 1s .85s cubic-bezier(.22,.61,.36,1) forwards}
#mb-splash .sp-bar{margin-top:40px;width:min(260px,70vw);height:4px;border-radius:4px;background:var(--sp-track);overflow:hidden;opacity:0;
  animation:mbSpIn .9s 1.1s forwards}
#mb-splash .sp-fill{height:100%;width:100%;border-radius:4px;transform-origin:left center;transform:scaleX(.04);
  background:linear-gradient(90deg,var(--sp-acc),var(--sp-acc2));transition:transform 1.1s cubic-bezier(.22,.61,.36,1)}
#mb-splash .sp-step{margin-top:16px;min-height:20px;font-size:13px;color:var(--sp-text2);opacity:0;
  transition:opacity .45s ease;animation:mbSpIn .9s 1.3s forwards}
#mb-splash .sp-step.swap{opacity:0!important}
#mb-splash.sp-leave{opacity:0;pointer-events:none}
#mb-splash.sp-leave .sp-center{transform:scale(1.045) translateY(-8px)}
@keyframes mbSpIn{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
@keyframes mbSpDraw{to{stroke-dashoffset:0}}
@keyframes mbSpFloat{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}
@keyframes mbSpRing{0%{opacity:.5;transform:scale(1)}100%{opacity:0;transform:scale(1.7)}}
@keyframes mbSpDriftA{to{transform:translate(9vmax,7vmax) scale(1.12)}}
@keyframes mbSpDriftB{to{transform:translate(-8vmax,-6vmax) scale(1.08)}}
@media (prefers-reduced-motion:reduce){
  #mb-splash,#mb-splash *{animation:none!important;transition-duration:.15s!important}
  #mb-splash .sp-logo,#mb-splash .sp-name,#mb-splash .sp-sub,#mb-splash .sp-bar,#mb-splash .sp-step{opacity:1}
  #mb-splash .sp-logo path{stroke-dashoffset:0;opacity:1}}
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
    var t0=Date.now(), finished=false, step='', fontsOk=false, timer=null;
    var el=document.createElement('div');
    el.id='mb-splash';el.setAttribute('role','status');el.setAttribute('aria-live','polite');
    el.innerHTML='<div class="sp-glow a"></div><div class="sp-glow b"></div><div class="sp-center">'
      +'<div class="sp-logo"><span class="sp-ring"></span><span class="sp-ring r2"></span>'
      +'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">'
      +'<path pathLength="1" d="M7 3c0 6 10 6 10 12s-10 6-10 6"/><path pathLength="1" d="M17 3c0 6-10 6-10 12s10 6 10 6"/>'
      +'<path d="M8.5 8h7M8.5 16h7" opacity=".7"/></svg></div>'
      +'<div class="sp-name">Model Breeder</div><div class="sp-sub">Merge · Bake · Generate</div>'
      +'<div class="sp-bar"><div class="sp-fill"></div></div><div class="sp-step">Starting…</div></div>';
    root.classList.add('mb-splashing');
    root.appendChild(el);
    var fill=el.querySelector('.sp-fill'), label=el.querySelector('.sp-step');
    el.style.transitionDuration=FADE+'ms';el.querySelector('.sp-center').style.transitionDuration=FADE+'ms';
    function setStep(pct,text){
      if(fill)fill.style.transform='scaleX('+Math.max(.04,Math.min(1,pct/100))+')';
      if(text&&text!==step){step=text;label.classList.add('swap');
        setTimeout(function(){label.textContent=text;label.classList.remove('swap')},reduce?0:420);}
    }
    function finish(){
      if(finished)return;finished=true;clearInterval(timer);
      setStep(100,'Ready');
      setTimeout(function(){
        el.classList.add('sp-leave');
        setTimeout(function(){
          try{el.remove()}catch(e){}
          root.classList.remove('mb-splashing');
          try{sessionStorage.setItem('mbSplashSeen','1')}catch(e){}
        },FADE+80);
      },HOLD);
    }
    try{(document.fonts&&document.fonts.ready?document.fonts.ready:Promise.resolve()).then(function(){fontsOk=true},function(){fontsOk=true})}
    catch(e){fontsOk=true}
    setTimeout(finish,HARD);
    timer=setInterval(function(){
      if(finished)return;
      var age=Date.now()-t0;
      var chips=document.querySelector('.gradio-container .mb-chips');
      var uiReady=!!chips;
      var warming=uiReady&&/Warming up/i.test(chips.textContent||'');
      if(!uiReady){setStep(fontsOk?34:14,fontsOk?'Building the interface…':'Loading styles…');return;}
      if(warming&&age<WARM){setStep(76,'Warming up the generator…');return;}
      setStep(94,'Almost ready…');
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
    js = (_JS.replace('__FIRST__', str(FIRST_MIN_MS)).replace('__REPEAT__', str(REPEAT_MIN_MS))
          .replace('__WARM__', str(WARM_WAIT_CAP_MS)).replace('__HARD__', str(HARD_CAP_MS))
          .replace('__FADE__', str(FADE_OUT_MS)))
    css = _CSS.replace('__FADE__', str(FADE_OUT_MS))
    return f'<style id="mb-splash-css">{css}</style><script id="mb-splash-js">{js}</script>'
