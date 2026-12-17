"""
Model Breeder — in-app dialogs (replaces the browser's own confirm() pop-up) and the About window.

One small, dependency-free script in the page <head>:

    window.mbDialog.confirm({title, body, ok, cancel, danger})  -> Promise<boolean>
    window.mbDialog.open({title, html, buttons:[{label, value, kind}]}) -> Promise<value>
    window.mbDialog.about()                                      -> opens the About window

Design rules: themed with the app's tokens (light, dark, accent), animated in and out (and silent when "Reduce
animations" or the system reduced-motion setting is on), keyboard friendly (Esc cancels, Enter confirms, Tab stays
inside the dialog, focus returns to where it was) and safe: titles and button labels are set as text; only `html`
bodies built by this app are inserted as markup, and anything that came from a file name goes through `esc()`.
"""
from __future__ import annotations

import html as _html
import json
import platform

APP_NAME = 'Model Breeder'
APP_EDITION = 'Gradio Edition'
APP_VERSION = '2.0'
APP_CREDIT = 'ParadiseLAB'          # shown in the About window; change here if you ship it under another name
APP_TAGLINE = 'Merge · Bake · Generate'

DIALOG_CSS = r"""
.mb-modal-backdrop { position: fixed; inset: 0; z-index: 100000; display: grid; place-items: center; padding: 20px;
  background: rgba(8,10,18,.52); backdrop-filter: blur(3px); -webkit-backdrop-filter: blur(3px);
  animation: mbBackdropIn .18s ease both; }
.mb-modal-backdrop.closing { animation: mbBackdropOut .16s ease both; }
.mb-modal { width: min(520px, 100%); max-height: min(86vh, 760px); display: flex; flex-direction: column; overflow: hidden;
  background: var(--mb-surface, #fff); color: var(--mb-text, #0F1424); border: 1px solid var(--mb-border, #E3E6EE);
  border-radius: calc(var(--mb-radius, 16px) + 2px); box-shadow: 0 30px 80px -20px rgba(8,10,25,.55);
  animation: mbModalIn .24s cubic-bezier(.2,.9,.3,1.15) both; }
.mb-modal-backdrop.closing .mb-modal { animation: mbModalOut .16s ease both; }
.mb-modal.wide { width: min(640px, 100%); }
.mb-modal-head { display: flex; align-items: center; gap: 12px; padding: 18px 22px 6px; }
.mb-modal-icon { width: 38px; height: 38px; flex: none; border-radius: 12px; display: grid; place-items: center; font-size: 19px;
  background: var(--mb-accent-soft, #EEF0FF); color: var(--mb-accent-text, #3730A3); }
.mb-modal.danger .mb-modal-icon { background: var(--mb-bad-soft, #FDECEC); color: var(--mb-bad-text, #B42318); }
.mb-modal-title { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: -.01em; }
.mb-modal-body { padding: 8px 22px 6px; overflow: auto; font-size: 14px; line-height: 1.55; color: var(--mb-text-2, #3D4458);
  scrollbar-width: thin; }
.mb-modal-body p { margin: 0 0 10px; }
.mb-modal-body > ul { margin: 8px 0 4px; padding: 0; list-style: none; max-height: 220px; overflow: auto;
  border: 1px solid var(--mb-border, #E3E6EE); border-radius: 12px; background: var(--mb-surface-2, #F6F7FA); }
.mb-modal-body > ul li { display: flex; justify-content: space-between; gap: 14px; padding: 7px 12px; font-size: 13px;
  border-bottom: 1px solid var(--mb-border, #E3E6EE); }
.mb-modal-body > ul li:last-child { border-bottom: 0; }
.mb-modal-body > ul li span:first-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
.mb-modal-body > ul li span:last-child { color: var(--mb-text-3, #6B7287); flex: none; }
.mb-modal-foot { display: flex; justify-content: flex-end; gap: 10px; padding: 14px 22px 20px; }
.mb-modal-btn { height: 38px; padding: 0 18px; border-radius: var(--button-large-radius, 10px); font: inherit; font-size: 13.5px;
  font-weight: 600; cursor: pointer; border: 1px solid var(--mb-border-strong, #CDD2DE); background: var(--mb-surface, #fff);
  color: var(--mb-text, #0F1424); transition: transform .08s ease, background .15s ease, box-shadow .15s ease, border-color .15s ease; }
.mb-modal-btn:hover { background: var(--mb-surface-2, #F6F7FA); transform: translateY(-1px); }
.mb-modal-btn:active { transform: scale(.965); }
.mb-modal-btn.primary { background: var(--mb-accent, #4F46E5); border-color: var(--mb-accent, #4F46E5); color: #fff; }
.mb-modal-btn.primary:hover { background: var(--mb-accent-hover, #4338CA); box-shadow: 0 8px 20px -10px var(--mb-accent, #4F46E5); }
.mb-modal-btn.danger { background: #E5484D; border-color: #E5484D; color: #fff; }
.mb-modal-btn.danger:hover { background: #D13A3F; box-shadow: 0 8px 20px -10px #E5484D; }
.mb-modal-btn:focus-visible { outline: 2px solid var(--mb-accent, #4F46E5); outline-offset: 2px; }
.mb-modal-x { margin-left: auto; width: 32px; height: 32px; border-radius: 50%; border: 0; background: transparent; cursor: pointer;
  color: var(--mb-text-3, #6B7287); font-size: 20px; line-height: 1; transition: background .15s ease, transform .15s ease; }
.mb-modal-x:hover { background: var(--mb-surface-3, #ECEEF4); color: var(--mb-text, #0F1424); transform: rotate(90deg); }
@keyframes mbBackdropIn  { from { opacity: 0; } to { opacity: 1; } }
@keyframes mbBackdropOut { from { opacity: 1; } to { opacity: 0; } }
@keyframes mbModalIn  { from { opacity: 0; transform: translateY(14px) scale(.94); } to { opacity: 1; transform: none; } }
@keyframes mbModalOut { from { opacity: 1; transform: none; } to { opacity: 0; transform: translateY(8px) scale(.97); } }
html[data-mb-dialog] body { overflow: hidden; }

/* About window */
.mb-about-hero { display: flex; align-items: center; gap: 16px; padding: 4px 0 14px; }
.mb-about-logo { width: 58px; height: 58px; border-radius: 16px; display: grid; place-items: center; color: #fff; flex: none;
  background: linear-gradient(135deg, var(--mb-accent-2, #818CF8), var(--mb-accent, #4F46E5)); box-shadow: 0 10px 24px -8px var(--mb-accent, #4F46E5); }
.mb-about-name { font-size: 21px; font-weight: 750; letter-spacing: -.02em; color: var(--mb-text, #0F1424); line-height: 1.15; }
.mb-about-sub { font-size: 13px; color: var(--mb-text-3, #6B7287); margin-top: 3px; }
.mb-about-badges { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.mb-about-badge { font-size: 11.5px; font-weight: 600; padding: 3px 10px; border-radius: 999px; background: var(--mb-accent-soft, #EEF0FF);
  color: var(--mb-accent-text, #3730A3); }
.mb-about-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 6px 0 12px; }
.mb-about-card { padding: 11px 13px; border: 1px solid var(--mb-border, #E3E6EE); border-radius: 12px; background: var(--mb-surface-2, #F6F7FA);
  transition: transform .15s ease, border-color .15s ease; }
.mb-about-card:hover { transform: translateY(-2px); border-color: var(--mb-accent, #4F46E5); }
.mb-about-card b { display: block; font-size: 13px; color: var(--mb-text, #0F1424); margin-bottom: 2px; }
.mb-about-card span { font-size: 12.5px; color: var(--mb-text-3, #6B7287); line-height: 1.45; }
.mb-about-h { font-size: 11.5px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--mb-text-3, #6B7287); margin: 14px 0 6px; }
.mb-about-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.mb-about-table td { padding: 5px 0; border-bottom: 1px solid var(--mb-border, #E3E6EE); vertical-align: top; }
.mb-about-table td:first-child { color: var(--mb-text-3, #6B7287); width: 38%; padding-right: 12px; }
.mb-about-table td:last-child { color: var(--mb-text, #0F1424); word-break: break-word; }
.mb-about-table tr:last-child td { border-bottom: 0; }
.mb-upd-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.mb-upd-msg { font-size: 13px; color: var(--mb-text-2, #3A4157); flex: 1 1 220px; line-height: 1.45; }
.mb-upd-msg.ok { color: #1E9E5A; font-weight: 600; } .mb-upd-msg.new { color: var(--mb-accent-text, #3730A3); font-weight: 700; } .mb-upd-msg.bad { color: #E5484D; }
.mb-upd-notes { margin: 10px 0 0; padding: 10px 12px; border: 1px solid var(--mb-border, #E3E6EE); border-radius: 10px; background: var(--mb-surface-2, #F6F7FA);
  font-size: 12.5px; line-height: 1.5; color: var(--mb-text-3, #6B7287); white-space: pre-wrap; max-height: 130px; overflow: auto; }
.mb-upd-actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
a.mb-modal-btn { display: inline-flex; align-items: center; text-decoration: none; }
.mb-upd-fresh { animation: mbRise .28s ease both; }
.mb-about-foot { font-size: 12px; color: var(--mb-text-3, #6B7287); text-align: center; padding: 8px 0 2px; }
@media (max-width: 520px) { .mb-about-grid { grid-template-columns: 1fr; } .mb-modal-foot { flex-direction: column-reverse; }
  .mb-modal-btn { width: 100%; } }

/* the header (?) button */
.mb-header button.mb-about-btn, button.mb-about-btn { width: 34px !important; min-width: 34px !important; padding: 0 !important; border-radius: 50% !important;
  font-weight: 700 !important; font-size: 15px !important; border: 1px solid var(--mb-border-strong, #CDD2DE) !important;
  background: var(--mb-surface, #fff) !important; color: var(--mb-text-2, #3D4458) !important; flex: none !important; }
.mb-header button.mb-about-btn:hover:not(:disabled) { background: var(--mb-accent-soft, #EEF0FF) !important; color: var(--mb-accent-text, #3730A3) !important;
  border-color: var(--mb-accent, #4F46E5) !important; transform: rotate(12deg) scale(1.06); }
@media (prefers-reduced-motion: reduce) { .mb-modal-backdrop, .mb-modal, .mb-modal-backdrop.closing { animation-duration: .001ms !important; } }
"""

DIALOG_JS = r"""
(function(){
  if (window.mbDialog) return;
  var ABOUT = __ABOUT__;
  function esc(t){ var d=document.createElement('div'); d.textContent=String(t==null?'':t); return d.innerHTML; }
  function reduced(){
    try{ if(window.mbSettings&&window.mbSettings.get().reduce_motion) return true; }catch(e){}
    return !!(window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches);
  }
  var openCount=0;
  function open(o){
    o=o||{};
    return new Promise(function(resolve){
      var prev=document.activeElement, done=false;
      var bd=document.createElement('div'); bd.className='mb-modal-backdrop';
      var m=document.createElement('div'); m.className='mb-modal'+(o.danger?' danger':'')+(o.wide?' wide':'');
      m.setAttribute('role','dialog'); m.setAttribute('aria-modal','true');
      var tid='mb-modal-t'+(++openCount); m.setAttribute('aria-labelledby',tid);
      var head=document.createElement('div'); head.className='mb-modal-head';
      if(o.icon){ var ic=document.createElement('div'); ic.className='mb-modal-icon'; ic.textContent=o.icon; head.appendChild(ic); }
      var h=document.createElement('h2'); h.className='mb-modal-title'; h.id=tid; h.textContent=o.title||''; head.appendChild(h);
      var x=document.createElement('button'); x.className='mb-modal-x'; x.type='button'; x.setAttribute('aria-label','Close'); x.textContent='×';
      head.appendChild(x);
      var body=document.createElement('div'); body.className='mb-modal-body'; body.innerHTML=o.html||'';
      var foot=document.createElement('div'); foot.className='mb-modal-foot';
      var btns=(o.buttons&&o.buttons.length)?o.buttons:[{label:'Close',value:true,kind:'primary'}];
      var els=btns.map(function(b){
        var e=document.createElement('button'); e.type='button'; e.className='mb-modal-btn'+(b.kind?' '+b.kind:'');
        e.textContent=b.label; e.addEventListener('click',function(){ close(b.value); }); foot.appendChild(e); return e;
      });
      m.appendChild(head); m.appendChild(body); m.appendChild(foot); bd.appendChild(m);
      function close(v){
        if(done) return; done=true; document.removeEventListener('keydown',key,true);
        var fin=function(){ if(bd.parentNode) bd.parentNode.removeChild(bd);
          if(!document.querySelector('.mb-modal-backdrop')) document.documentElement.removeAttribute('data-mb-dialog');
          try{ if(prev&&prev.focus) prev.focus(); }catch(e){} resolve(v); };
        if(reduced()) return fin();
        bd.classList.add('closing'); setTimeout(fin,170);
      }
      var cancelValue=(o.cancelValue===undefined)?false:o.cancelValue;
      function key(e){
        if(e.key==='Escape'){ e.preventDefault(); e.stopPropagation(); close(cancelValue); }
        else if(e.key==='Tab'){
          var f=[].slice.call(m.querySelectorAll('button,[href],input,select,textarea,[tabindex]:not([tabindex="-1"])')).filter(function(n){return !n.disabled&&n.offsetParent!==null;});
          if(!f.length) return; var first=f[0], last=f[f.length-1];
          if(e.shiftKey&&document.activeElement===first){ e.preventDefault(); last.focus(); }
          else if(!e.shiftKey&&document.activeElement===last){ e.preventDefault(); first.focus(); }
          else if(!m.contains(document.activeElement)){ e.preventDefault(); first.focus(); }
        }
      }
      document.addEventListener('keydown',key,true);
      x.addEventListener('click',function(){ close(cancelValue); });
      bd.addEventListener('mousedown',function(e){ if(e.target===bd) close(cancelValue); });
      document.documentElement.setAttribute('data-mb-dialog','1');
      document.body.appendChild(bd);
      var def=els[o.defaultIndex==null?els.length-1:o.defaultIndex]; setTimeout(function(){ try{ (def||x).focus(); }catch(e){} },30);
    });
  }
  function confirm(o){
    o=o||{};
    return open({title:o.title,html:o.html||('<p>'+esc(o.body||'')+'</p>'),icon:o.icon||(o.danger?'!':'?'),danger:!!o.danger,
      wide:!!o.wide,defaultIndex:o.danger?0:1,   // a destructive confirm starts on Cancel
      buttons:[{label:o.cancel||'Cancel',value:false},{label:o.ok||'OK',value:true,kind:o.danger?'danger':'primary'}]});
  }
  function about(){
    var A=ABOUT, rows=(A.system||[]).map(function(r){ return '<tr><td>'+esc(r[0])+'</td><td>'+esc(r[1])+'</td></tr>'; }).join('');
    var cards=(A.features||[]).map(function(f){ return '<div class="mb-about-card"><b>'+esc(f[0])+'</b><span>'+esc(f[1])+'</span></div>'; }).join('');
    var tips=(A.tips||[]).map(function(t){ return '<tr><td>'+esc(t[0])+'</td><td>'+esc(t[1])+'</td></tr>'; }).join('');
    var html='<div class="mb-about-hero"><div class="mb-about-logo">'+A.logo+'</div><div><div class="mb-about-name">'+esc(A.name)+'</div>'
      +'<div class="mb-about-sub">'+esc(A.tagline)+'</div><div class="mb-about-badges"><span class="mb-about-badge">v'+esc(A.version)+'</span>'
      +'<span class="mb-about-badge">'+esc(A.edition)+'</span></div></div></div>'
      +'<p>'+esc(A.summary)+'</p>'
      +'<div class="mb-about-h">'+esc(A.h_features)+'</div><div class="mb-about-grid">'+cards+'</div>'
      +'<div class="mb-about-h">'+esc(A.h_tips)+'</div><table class="mb-about-table">'+tips+'</table>'
      +'<div class="mb-about-h">'+esc(A.h_system)+'</div><table class="mb-about-table">'+rows+'</table>'
      +'<div class="mb-about-h">'+esc(A.u.h)+'</div><div class="mb-upd-row"><span class="mb-upd-msg" id="mb-upd-msg">'+esc(A.u.hint)+'</span>'
      +'<button type="button" class="mb-modal-btn" id="mb-upd-btn">'+esc(A.u.check)+'</button></div><div id="mb-upd-out"></div>'
      +'<div class="mb-about-foot">'+esc(A.footer)+'</div>';
    var p=open({title:A.title,html:html,icon:'i',wide:true,buttons:[{label:A.close,value:true,kind:'primary'}]});
    wireUpdates(A.u);
    return p;
  }
  function safeUrl(u){ return typeof u==='string' && (u.indexOf('https://github.com/')===0 || u.indexOf('https://api.github.com/')===0) ? u : ''; }
  function wireUpdates(U){
    var btn=document.getElementById('mb-upd-btn'), msg=document.getElementById('mb-upd-msg'), out=document.getElementById('mb-upd-out');
    if(!btn) return;
    function say(t,cls){ msg.textContent=t; msg.className='mb-upd-msg'+(cls?' '+cls:''); }
    btn.addEventListener('click',function(){
      btn.disabled=true; out.textContent=''; say(U.checking);
      var base=''; try{ base=((window.gradio_config&&window.gradio_config.root)||'').replace(/\/$/,''); }catch(e){}
      fetch(base+'/mb-update/check',{credentials:'same-origin',cache:'no-store'}).then(function(r){ return r.json(); }).then(function(d){
        btn.disabled=false; btn.textContent=U.again;
        if(d.status==='current'){ say(U.current.replace('{}',d.current),'ok'); }
        else if(d.status==='none'){ say(U.none); }
        else if(d.status==='update'){
          say(U.available.replace('{}',d.latest),'new');
          var h='';
          if(d.notes){ h+='<div class="mb-upd-notes mb-upd-fresh" data-no-i18n="1"></div>'; }
          h+='<div class="mb-upd-actions mb-upd-fresh">';
          h+='<button type="button" class="mb-modal-btn primary" id="mb-upd-now">'+esc(U.now)+'</button>';
          if(safeUrl(d.download)) h+='<a class="mb-modal-btn" id="mb-upd-dl" target="_blank" rel="noopener noreferrer">'+esc(U.download)+'</a>';
          if(safeUrl(d.page)) h+='<a class="mb-modal-btn" id="mb-upd-pg" target="_blank" rel="noopener noreferrer">'+esc(U.notes)+'</a>';
          h+='</div><div class="mb-about-foot">'+esc(U.how)+'</div>';
          out.innerHTML=h;
          var nowb=document.getElementById('mb-upd-now');
          if(nowb) nowb.addEventListener('click',function(){
            if(window.mbUpdater){ document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true})); window.mbUpdater.start({from:d.current,to:d.latest}); } });
          var dl=document.getElementById('mb-upd-dl'); if(dl) dl.href=safeUrl(d.download);
          var pg=document.getElementById('mb-upd-pg'); if(pg) pg.href=safeUrl(d.page);
          var nb=out.querySelector('.mb-upd-notes'); if(nb) nb.textContent=d.notes;
        } else { say(d.reason==='rate'?U.rate:U.offline,'bad'); }
      }).catch(function(){ btn.disabled=false; say(U.offline,'bad'); });
    });
  }
  window.mbDialog={open:open,confirm:confirm,about:about,esc:esc};
})();
"""

_LOGO_SVG = ('<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
             'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 3c0 4 10 6 10 10s-10 6-10 10"/>'
             '<path d="M17 3c0 4-10 6-10 10s10 6 10 10"/><path d="M8.5 7h7M7.5 12h9M8.5 17h7"/></svg>')


def _system_rows(data_dir: str = '') -> list:
    """Read-only facts shown in About. Everything is best effort; a missing library is simply left out."""
    rows = [['Python', platform.python_version()], ['System', f'{platform.system()} {platform.release()}']]
    try:
        import gradio
        rows.append(['Gradio', gradio.__version__])
    except Exception:
        pass
    try:
        import torch
        rows.append(['PyTorch', torch.__version__])
        if torch.cuda.is_available():
            rows.append(['GPU', torch.cuda.get_device_name(0)])
        else:
            rows.append(['GPU', 'none (CPU mode)'])
    except Exception:
        pass
    if data_dir:
        rows.append(['Workspace', str(data_dir)])
    return rows


def about_payload(data_dir: str = '') -> dict:
    return {
        'name': APP_NAME, 'version': APP_VERSION, 'edition': APP_EDITION, 'tagline': APP_TAGLINE, 'logo': _LOGO_SVG,
        'title': f'About {APP_NAME}',
        'summary': ('A local web app for merging Stable Diffusion checkpoints, baking LoRAs and VAEs, quantizing big models '
                    'and generating images. Everything runs on your own machine: your models never leave it.'),
        'h_features': 'What it does', 'h_tips': 'Good to know', 'h_system': 'This installation',
        'features': [
            ['Merge', 'Eight checkpoint merge methods with per-block weights, plus LoRA and VAE baking.'],
            ['Generate', 'Load SD1.5, SDXL, Z-Image, Krea 2 or Anima and preview results as they form.'],
            ['Quantize', 'FP8, NVFP4, INT4 and INT8 conversion with an error report and one-click restore.'],
            ['Library', 'Upload, inspect and delete models. Nothing is ever overwritten.'],
        ],
        'tips': [
            ['Stop', 'The header Stop button cancels any running job safely.'],
            ['Lock', 'Settings → Security can require a passcode, password or pattern.'],
            ['Appearance', 'Settings changes theme, accent colour, text size and language instantly.'],
            ['Quit app', 'Shuts everything down and frees RAM and VRAM.'],
        ],
        'system': _system_rows(data_dir),
        'footer': f'Made by {APP_CREDIT} · MIT licence',
        'close': 'Close',
        'u': {'h': 'Updates', 'check': 'Check for updates', 'again': 'Check again', 'checking': 'Checking…',
              'hint': 'Only runs when you press the button. Nothing is sent except a normal request to GitHub.',
              'current': "You're up to date (v{}).", 'available': 'Version {} is available.', 'none': 'No releases have been published yet.',
              'now': 'Update now', 'download': 'Download zip', 'notes': 'Release notes',
              'how': 'Update now installs it for you and keeps your models and settings. Or download the zip and extract it over your folder yourself.',
              'offline': "Couldn't reach GitHub. Check your internet connection.",
              'rate': 'GitHub is limiting requests right now. Try again in a few minutes.'},
    }


def head_html(data_dir: str = '') -> str:
    js = DIALOG_JS.replace('__ABOUT__', json.dumps(about_payload(data_dir)).replace('</', '<\\/'))
    return f'<style id="mb-dialog-css">{DIALOG_CSS}</style><script id="mb-dialog-js">{js}</script>'


def esc(text) -> str:
    return _html.escape(str(text), quote=True)
