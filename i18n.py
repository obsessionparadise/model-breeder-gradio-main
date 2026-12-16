"""
Model Breeder — interface languages.

How it works (and its honest limits)
------------------------------------
The app's texts are written in English in the Python code. Instead of rewriting thousands of strings, a small script in
the page <head> swaps the text the person SEES for a translation, directly in the browser:

* it looks every visible text (and placeholder / tooltip) up in a table (`i18n_data.txt`, one line per English text,
  one column per language) and replaces it; text with changing numbers uses `{}` templates ("RAM {} / {} GB free");
* it keeps watching the page, so text Gradio adds later (new tabs, notices, pop-ups) is translated too;
* the original English is remembered, so switching back to English restores it exactly. Nothing in the app's logic,
  values or file names is touched; only what is displayed.

A text that is not in the table simply stays English. Log output, error details, model names and file names are never
translated on purpose. Adding or fixing a translation = edit one line of `i18n_data.txt`.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

LANGUAGES = {          # code -> name written in that language (shown in the picker)
    'en': 'English', 'es': 'Español', 'fr': 'Français', 'de': 'Deutsch', 'pt': 'Português (Brasil)', 'it': 'Italiano',
    'ru': 'Русский', 'zh': '简体中文', 'ja': '日本語', 'ko': '한국어', 'hi': 'हिन्दी',
}
_COLUMNS = ['es', 'fr', 'de', 'pt', 'it', 'ru', 'zh', 'ja', 'ko', 'hi']      # order of the columns in i18n_data.txt
DATA_FILE = Path(__file__).with_name('i18n_data.txt')
SEP = ' ¦ '

# texts shown on the lock screen (a separate small page): only these are sent to it
LOCK_KEYS = [
    'Model Breeder is locked', 'Enter your passcode to continue.', 'Enter your password to continue.',
    'Draw your pattern on the numbered pad, or type its numbers.', 'Unlock', 'Unlocked', 'Wrong passcode. Try again.',
    'Wrong password. Try again.', 'Wrong pattern. Try again.', 'Too many wrong tries. Try again in {} s.',
    'Too many wrong tries. Try again in {} min.', 'Could not reach the app. Is it still running?',
    'Use at least {} numbers', 'Pattern pad. Numbers are laid out like a numeric keypad. Type the digits 1 to 9 to enter a pattern.',
]


def norm(text: str) -> str:
    return ' '.join(str(text).split())


@lru_cache(maxsize=1)
def table() -> dict:
    """{english: {code: translation}} parsed from i18n_data.txt (bad lines are ignored, never fatal)."""
    out = {}
    try:
        for line in DATA_FILE.read_text(encoding='utf-8').splitlines():
            if not line.strip() or line.startswith('#'):
                continue
            parts = line.split(SEP)
            if len(parts) != 1 + len(_COLUMNS):
                continue
            eng = norm(parts[0])
            out[eng] = {code: parts[i + 1].strip() for i, code in enumerate(_COLUMNS) if parts[i + 1].strip()}
    except OSError:
        pass
    return out


def packs(keys=None) -> dict:
    """{code: {english: translation}} for every language except English; `keys` limits it to those English texts."""
    tb = table()
    want = None if keys is None else {norm(k) for k in keys}
    res = {c: {} for c in _COLUMNS}
    for eng, tr in tb.items():
        if want is not None and eng not in want:
            continue
        for c, t in tr.items():
            res[c][eng] = t
    return res


JS = r"""
(function(){
  if (window.mbI18n) return;
  var PACK=__PACK__, LANG='en', BAD={SCRIPT:1,STYLE:1,TEXTAREA:1,NOSCRIPT:1,INPUT:1,SELECT:1}, ATTRS=['placeholder','title','aria-label'];
  var cache={};
  function norm(s){ return String(s).replace(/\s+/g,' ').trim(); }
  function esc(s){ return s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'); }
  function build(code){
    var m=PACK[code]||{}, pats=[];
    Object.keys(m).forEach(function(k){
      if(k.indexOf('{}')<0) return;
      var parts=k.split('{}'), re=new RegExp('^'+parts.map(esc).join('(.+?)')+'$');
      pats.push([re,m[k],parts.length-1]);
    });
    pats.sort(function(a,b){ return b[0].source.length-a[0].source.length; });
    return {m:m,pats:pats};
  }
  function lookup(key){
    var c=cache[LANG]||(cache[LANG]=build(LANG)), t=c.m[key];
    if(t!==undefined) return t;
    for(var i=0;i<c.pats.length;i++){
      var r=c.pats[i][0].exec(key); if(!r) continue;
      var out=c.pats[i][1].split('{}'), res=out[0];
      for(var g=1;g<out.length;g++){ var cap=r[g]; res+=(c.m[cap]!==undefined?c.m[cap]:cap)+out[g]; }
      return res;
    }
    return null;
  }
  function skip(el){ return !el||BAD[el.tagName]||(el.closest&&el.closest('.mb-log,[data-no-i18n]')); }
  function doText(n){
    var v=n.nodeValue;
    if(n.__mbT!==undefined&&v===n.__mbT) return;           // our own write
    n.__mbT=undefined; n.__mbO=undefined;
    if(LANG==='en'||!v) return;
    var key=norm(v); if(!key||skip(n.parentElement)) return;
    var t=lookup(key); if(t===null) return;
    var lead=v.match(/^\s*/)[0], trail=v.match(/\s*$/)[0];
    n.__mbO=v; n.__mbT=lead+t+trail; n.nodeValue=n.__mbT;
  }
  function undoText(n){ if(n.__mbT!==undefined){ if(n.nodeValue===n.__mbT) n.nodeValue=n.__mbO; n.__mbT=undefined; n.__mbO=undefined; } }
  function doAttrs(el){
    if(el.nodeType!==1) return; var st=el.__mbA||(el.__mbA={});
    ATTRS.forEach(function(a){
      var v=el.getAttribute(a); if(v===null) return;
      var s=st[a]; if(s&&v===s.t) return; delete st[a];
      if(LANG==='en'||skip(el)&&el.tagName!=='INPUT'&&el.tagName!=='TEXTAREA') return;
      var t=lookup(norm(v)); if(t===null) return;
      st[a]={o:v,t:t}; el.setAttribute(a,t);
    });
  }
  function undoAttrs(el){
    var st=el.__mbA; if(!st) return;
    ATTRS.forEach(function(a){ if(st[a]){ if(el.getAttribute(a)===st[a].t) el.setAttribute(a,st[a].o); delete st[a]; } });
  }
  function walk(root,fn,fa){
    if(!root) return;
    if(root.nodeType===3){ fn(root); return; }
    if(root.nodeType!==1) return;
    fa(root);
    var tw=document.createTreeWalker(root,NodeFilter.SHOW_TEXT|NodeFilter.SHOW_ELEMENT,null), n;
    while((n=tw.nextNode())){ if(n.nodeType===3) fn(n); else fa(n); }
  }
  var pending=new Set(), timer=0;
  function flush(){
    timer=0; var list=Array.from(pending); pending.clear();
    list.forEach(function(n){ if(n.isConnected===false) return;
      if(n.nodeType===3) doText(n); else walk(n,doText,doAttrs); });
  }
  function queue(n){ pending.add(n); if(!timer) timer=setTimeout(flush,25); }
  var mo=null;
  function start(){
    if(mo||!document.body) return;
    mo=new MutationObserver(function(ms){
      for(var i=0;i<ms.length;i++){ var m=ms[i];
        if(m.type==='characterData') queue(m.target);
        else if(m.type==='attributes') { if(m.target.nodeType===1){ doAttrs(m.target); } }
        else m.addedNodes.forEach(function(a){ if(a.nodeType===1||a.nodeType===3) queue(a); });
      }
    });
    mo.observe(document.body,{childList:true,subtree:true,characterData:true,attributes:true,attributeFilter:ATTRS});
  }
  function set(code){
    code=(code&&(PACK[code]||code==='en'))?code:'en';
    if(document.body) walk(document.body,undoText,undoAttrs);
    LANG=code; try{ document.documentElement.setAttribute('lang',code); }catch(e){}
    if(code!=='en'&&document.body){ start(); walk(document.body,doText,doAttrs); }
  }
  function init(){
    var c='en'; try{ c=(window.mbSettings&&window.mbSettings.get().language)||''; }catch(e){}
    if(!c){ try{ c=(JSON.parse(localStorage.getItem('mb-settings-v1')||'{}')||{}).language||'en'; }catch(e){ c='en'; } }
    start(); set(c);
  }
  window.mbI18n={set:set,get:function(){return LANG;},lookup:function(s){ return lookup(norm(s)); }};
  if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',init); else init();
  window.addEventListener('load',function(){ if(LANG!=='en') set(LANG); });
})();
"""


def head_html() -> str:
    js = JS.replace('__PACK__', json.dumps(packs(), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/'))
    return f'<script id="mb-i18n-js">{js}</script>'


def lock_script() -> str:
    """The same translator for the lock page, carrying only the few texts that page uses."""
    js = JS.replace('__PACK__', json.dumps(packs(LOCK_KEYS), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/'))
    return f'<script>{js}</script>'
