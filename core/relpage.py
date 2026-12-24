"""Settings -> Updates: the newest version on top, then every release since the first one, each one a collapsible
section that shows its release notes. Data comes from ``GET /mb-update/releases`` (see updates.py), which falls back to
the CHANGELOG.md that ships with the app when GitHub cannot be reached.

Browser side only; like dialogs.py it is one small script in the page <head> (``window.mbReleases``). Everything that
came from GitHub is set with textContent, notes go through the same tiny markdown renderer as the About window
(bold, code, bullets, headings only) and links are only used when they point at github.com.
"""
from __future__ import annotations

import json

TEXT = {
    'loading': 'Loading releases…',
    'check': 'Check for updates',
    'checking': 'Checking…',
    'latest_h': 'Latest version',
    'all_h': 'All releases',
    'expand': 'Expand all',
    'collapse': 'Collapse all',
    'current': "You're up to date (v{}).",
    'available': 'Version {} is available.',
    'none': 'No releases have been published yet.',
    'now': 'Update now',
    'download': 'Download zip',
    'page': 'Open on GitHub',
    'how': 'Update now installs it for you and keeps your models and settings. Or download the zip and extract it over your folder yourself.',
    'offline': "Couldn't reach GitHub, so this list comes from the changelog that came with this copy. Check your internet connection.",
    'rate': 'GitHub is limiting requests right now, so this list comes from the changelog that came with this copy. Try again in a few minutes.',
    'b_latest': 'Latest',
    'b_installed': 'Installed',
    'b_pre': 'Pre-release',
    'b_new': 'New',
    'no_notes': 'No release notes were written for this version.',
    'count': '{} releases',
    'hint': 'Only runs when you open this page or press the button. Nothing is sent except a normal request to GitHub.',
}

CSS = r"""
.mb-rel { display: flex; flex-direction: column; gap: 14px; }
.mb-rel-top { border: 1px solid var(--mb-border, #E3E6EE); border-radius: var(--mb-radius, 16px); background: var(--mb-surface, #fff); padding: 16px 18px; }
.mb-rel-top.new { border-color: var(--mb-accent, #4F46E5); box-shadow: 0 10px 30px -18px var(--mb-accent, #4F46E5); }
.mb-rel-h { font-size: 11.5px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--mb-text-3, #6B7287); margin: 0 0 8px; }
.mb-rel-big { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.mb-rel-ver { font-size: 26px; font-weight: 780; letter-spacing: -.02em; color: var(--mb-text, #0F1424); }
.mb-rel-date { font-size: 13px; color: var(--mb-text-3, #6B7287); }
.mb-rel-msg { font-size: 13.5px; margin: 8px 0 0; color: var(--mb-text-2, #3A4157); line-height: 1.5; }
.mb-rel-msg.ok { color: #1E9E5A; font-weight: 600; } .mb-rel-msg.new { color: var(--mb-accent-text, #3730A3); font-weight: 700; }
.mb-rel-msg.warn { color: #B26A00; }
.mb-rel-acts { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
.mb-rel .mb-rel-btn, .mb-rel button.mb-rel-btn { height: 36px; padding: 0 16px; border-radius: var(--button-large-radius, 10px); font: inherit; font-size: 13px; font-weight: 600; cursor: pointer;
  display: inline-flex; align-items: center; text-decoration: none !important; border: 1px solid var(--mb-border-strong, #CDD2DE) !important; background: var(--mb-surface, #fff) !important;
  color: var(--mb-text, #0F1424) !important; transition: transform .08s ease, background .15s ease; }
.mb-rel .mb-rel-btn:hover:not(:disabled) { background: var(--mb-surface-2, #F6F7FA) !important; transform: translateY(-1px); }
.mb-rel-btn:active:not(:disabled) { transform: scale(.97); } .mb-rel-btn:disabled { opacity: .6; cursor: default; }
.mb-rel .mb-rel-btn.primary { background: var(--mb-accent, #4F46E5) !important; border-color: var(--mb-accent, #4F46E5) !important; color: #fff !important; }
.mb-rel .mb-rel-btn.primary:hover:not(:disabled) { background: var(--mb-accent-hover, #4338CA) !important; }
.mb-rel-badge { font-size: 11px; font-weight: 700; padding: 2px 9px; border-radius: 999px; background: var(--mb-accent-soft, #EEF0FF); color: var(--mb-accent-text, #3730A3); white-space: nowrap; }
.mb-rel-badge.inst { background: #E3F6EC; color: #176B40; } .mb-rel-badge.pre { background: #FFF1D6; color: #8A5200; }
.mb-rel-badge.new { background: var(--mb-accent, #4F46E5); color: #fff; }
.mb-rel-listhead { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
.mb-rel-listhead .mb-rel-h { margin: 0; }
.mb-rel-tools { display: flex; gap: 6px; }
.mb-rel .mb-rel-tools .mb-rel-btn { height: 30px; padding: 0 12px; font-size: 12px; }
.mb-rel-list { display: flex; flex-direction: column; gap: 8px; }
details.mb-rel-item { border: 1px solid var(--mb-border, #E3E6EE); border-radius: 14px; background: var(--mb-surface, #fff); overflow: hidden;
  transition: border-color .15s ease; }
details.mb-rel-item:hover { border-color: var(--mb-border-strong, #CDD2DE); }
details.mb-rel-item[open] { border-color: var(--mb-accent, #4F46E5); }
details.mb-rel-item > summary { list-style: none; cursor: pointer; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; padding: 12px 14px; }
details.mb-rel-item > summary::-webkit-details-marker { display: none; }
details.mb-rel-item > summary::before { content: ''; width: 8px; height: 8px; flex: none; border-right: 2px solid var(--mb-text-3, #6B7287);
  border-bottom: 2px solid var(--mb-text-3, #6B7287); transform: rotate(-45deg); transition: transform .18s ease; margin-right: 2px; }
details.mb-rel-item[open] > summary::before { transform: rotate(45deg); }
details.mb-rel-item > summary:focus-visible { outline: 2px solid var(--mb-accent, #4F46E5); outline-offset: -2px; border-radius: 14px; }
.mb-rel-sv { font-weight: 700; font-size: 15px; color: var(--mb-text, #0F1424); }
.mb-rel-sn { font-size: 13px; color: var(--mb-text-3, #6B7287); flex: 1 1 140px; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mb-rel-sd { font-size: 12px; color: var(--mb-text-3, #6B7287); margin-left: auto; white-space: nowrap; }
.mb-rel-body { padding: 0 16px 14px 34px; animation: mbRise .22s ease both; }
.mb-rel-body .mb-upd-notes { max-height: none; margin: 0; border: 0; padding: 0; background: transparent; font-size: 13.5px; }
.mb-rel-body .mb-rel-acts { margin-top: 10px; }
.mb-rel-empty { font-size: 13.5px; color: var(--mb-text-3, #6B7287); padding: 6px 0; }
.mb-rel-hint { font-size: 12px; color: var(--mb-text-3, #6B7287); margin-top: 8px; }
@media (max-width: 560px) { .mb-rel-sd { margin-left: 0; } .mb-rel-ver { font-size: 22px; } }
@media (prefers-reduced-motion: reduce) { .mb-rel-body { animation: none; } details.mb-rel-item > summary::before { transition: none; } }
"""

JS = r"""
(function(){
  if (window.mbReleases) return;
  var T = __TEXT__, VERSION = __VERSION__, busy = false, loaded = false;
  function el(tag, cls, text){ var e=document.createElement(tag); if(cls) e.className=cls; if(text!=null) e.textContent=text; return e; }
  function safeUrl(u){ return typeof u==='string' && (u.indexOf('https://github.com/')===0 || u.indexOf('https://api.github.com/')===0) ? u : ''; }
  function base(){ try{ return ((window.gradio_config&&window.gradio_config.root)||'').replace(/\/$/,''); }catch(e){ return ''; } }
  function host(){ return document.getElementById('mb-rel-host'); }
  function link(text, href, cls){
    var a=el('a', cls||'mb-rel-btn', text); a.href=href; a.target='_blank'; a.rel='noopener noreferrer'; return a;
  }
  function badge(text, kind){ return el('span','mb-rel-badge'+(kind?' '+kind:''),text); }
  function notes(box, text){
    box.setAttribute('data-no-i18n','1');
    if(window.mbDialog && window.mbDialog.renderNotes && String(text||'').trim()){ window.mbDialog.renderNotes(box, text); }
    else { box.textContent = String(text||'').trim() || T.no_notes; if(!String(text||'').trim()) box.removeAttribute('data-no-i18n'); }
    if(!String(text||'').trim()){ box.textContent=T.no_notes; box.removeAttribute('data-no-i18n'); }
  }
  function actions(e, withNow){
    var a=el('div','mb-rel-acts');
    if(withNow){
      var b=el('button','mb-rel-btn primary',T.now); b.type='button';
      b.addEventListener('click',function(){ if(window.mbUpdater) window.mbUpdater.start({from:VERSION,to:e.version}); });
      a.appendChild(b);
    }
    if(safeUrl(e.download)) a.appendChild(link(T.download, e.download));
    if(safeUrl(e.page)) a.appendChild(link(T.page, e.page));
    return a;
  }
  function render(d){
    var h=host(); if(!h) return;
    h.textContent=''; var root=el('div','mb-rel');
    var rels=d.releases||[], latest=d.latest;
    // ---- top card: the newest version
    var top=el('div','mb-rel-top'+(d.update?' new':'')); top.appendChild(el('div','mb-rel-h',T.latest_h));
    if(!latest){
      top.appendChild(el('div','mb-rel-msg',T.none));
    } else {
      var big=el('div','mb-rel-big'); big.appendChild(el('span','mb-rel-ver','v'+latest.version));
      if(latest.installed) big.appendChild(badge(T.b_installed,'inst'));
      if(latest.prerelease) big.appendChild(badge(T.b_pre,'pre'));
      if(latest.newer) big.appendChild(badge(T.b_new,'new'));
      if(latest.published) big.appendChild(el('span','mb-rel-date',latest.published));
      top.appendChild(big);
      var msg;
      if(d.source!=='github') msg=el('div','mb-rel-msg warn', d.status==='rate'?T.rate:T.offline);
      else if(d.update) msg=el('div','mb-rel-msg new', T.available.replace('{}',latest.version));
      else msg=el('div','mb-rel-msg ok', T.current.replace('{}',d.current));
      top.appendChild(msg);
    }
    var acts=el('div','mb-rel-acts');
    var cb=el('button','mb-rel-btn',T.check); cb.type='button'; cb.id='mb-rel-check';
    cb.addEventListener('click',function(){ load(true); }); acts.appendChild(cb);
    if(d.update && latest){
      var nb=el('button','mb-rel-btn primary',T.now); nb.type='button'; nb.id='mb-rel-now';
      nb.addEventListener('click',function(){ if(window.mbUpdater) window.mbUpdater.start({from:d.current,to:latest.version}); });
      acts.insertBefore(nb,cb);
      if(safeUrl(latest.download)) acts.appendChild(link(T.download, latest.download));
    }
    if(latest && safeUrl(latest.page)) acts.appendChild(link(T.page, latest.page));
    top.appendChild(acts);
    top.appendChild(el('div','mb-rel-hint', d.update ? T.how : T.hint));
    root.appendChild(top);
    // ---- every release
    var lh=el('div','mb-rel-listhead'); lh.appendChild(el('div','mb-rel-h',T.all_h+' · '+T.count.replace('{}',rels.length)));
    var tools=el('div','mb-rel-tools');
    var ex=el('button','mb-rel-btn',T.expand); ex.type='button'; var co=el('button','mb-rel-btn',T.collapse); co.type='button';
    tools.appendChild(ex); tools.appendChild(co); lh.appendChild(tools); root.appendChild(lh);
    var list=el('div','mb-rel-list');
    rels.forEach(function(e,i){
      var det=el('details','mb-rel-item'); det.setAttribute('data-version',e.version); if(i===0) det.open=true;
      var sm=el('summary'); sm.appendChild(el('span','mb-rel-sv','v'+e.version));
      if(i===0) sm.appendChild(badge(T.b_latest));
      if(e.installed) sm.appendChild(badge(T.b_installed,'inst'));
      if(e.prerelease) sm.appendChild(badge(T.b_pre,'pre'));
      var nm=el('span','mb-rel-sn'); nm.setAttribute('data-no-i18n','1'); nm.textContent=String(e.name||'').replace(/^v?[\d.]+\s*[\u2014\u2013:-]?\s*/,''); sm.appendChild(nm);
      if(e.published) sm.appendChild(el('span','mb-rel-sd',e.published));
      det.appendChild(sm);
      var body=el('div','mb-rel-body'); var nbx=el('div','mb-upd-notes'); notes(nbx,e.notes); body.appendChild(nbx);
      var a=actions(e,false); if(a.childNodes.length) body.appendChild(a);
      det.appendChild(body); list.appendChild(det);
    });
    if(!rels.length) list.appendChild(el('div','mb-rel-empty',T.none));
    root.appendChild(list);
    function all(v){ [].forEach.call(list.querySelectorAll('details'),function(x){ x.open=v; }); }
    ex.addEventListener('click',function(){ all(true); }); co.addEventListener('click',function(){ all(false); });
    h.appendChild(root);
  }
  function load(fresh){
    var h=host(); if(!h || busy) return; busy=true;
    var cb=document.getElementById('mb-rel-check'); if(cb){ cb.disabled=true; cb.textContent=T.checking; }
    if(!loaded){ h.textContent=''; h.appendChild(el('div','mb-rel-empty',T.loading)); }
    fetch(base()+'/mb-update/releases'+(fresh?'?fresh=1':''),{credentials:'same-origin',cache:'no-store'})
      .then(function(r){ return r.json(); })
      .then(function(d){ busy=false; loaded=true; render(d); })
      .catch(function(){ busy=false; render({status:'offline',source:'local',current:VERSION,latest:null,update:false,releases:[]}); });
  }
  function clickTab(id){
    var t=document.querySelector('[role="tab"][aria-controls="'+id+'"]'); if(t){ t.click(); return true; } return false;
  }
  function show(){
    clickTab('mb-tab-settings');
    setTimeout(function(){ clickTab('mb-set-tab-updates'); },80);
  }
  window.mbReleases={load:load,show:show,render:render};
})();
"""


def head_html(version: str) -> str:
    js = JS.replace('__TEXT__', json.dumps(TEXT)).replace('__VERSION__', json.dumps(version)).replace('</', '<\\/')
    return f'<style id="mb-rel-css">{CSS}</style><script id="mb-rel-js">{js}</script>'
