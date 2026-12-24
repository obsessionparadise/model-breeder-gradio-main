"""
Model Breeder — user interface settings.

Everything here is *cosmetic*: theme mode, accent colour, shape, text, header items, motion. The settings are applied
in the browser by a tiny script in the page <head> (so the page never flashes the wrong theme and a change is instant,
without a round-trip or a reload that would wipe what you typed), kept in the browser's localStorage, and mirrored to
`<data dir>/ui_settings.json` so they survive a new Colab URL / another browser.

Safety: only known keys with values from fixed lists are ever accepted (the page script and `sanitize()` both
enforce it), and the only free-form value, a custom accent colour, must be #RRGGBB — nothing user-typed is put into
CSS or HTML.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

import i18n
import resources

ACCENTS = {
    'Indigo': '#4F46E5', 'Violet': '#7C3AED', 'Blue': '#2563EB', 'Teal': '#0D9488',
    'Emerald': '#059669', 'Rose': '#E11D48', 'Amber': '#D97706',
}
THEMES = ['Light', 'Dark', 'System']
SHAPES = ['Sharp', 'Default', 'Round']
TEXT_SIZES = ['Small', 'Default', 'Large']
FONTS = ['Default', 'System', 'Serif', 'Monospace']
WIDTHS = ['Narrow', 'Default', 'Wide', 'Full']
_LEGACY_HEADER = ['Status', 'Warm-up notice', 'RAM', 'CPU', 'GPU memory', 'GPU load',
                  'Stop button', 'Quit button', 'Tagline']              # the list before v2.2
HEADER_ITEMS = _LEGACY_HEADER + ['Disk activity', 'Resource mode']

DEFAULTS = {
    'theme': 'System', 'accent': 'Indigo', 'custom_accent': '#4F46E5', 'shape': 'Default',
    'text': 'Default', 'font': 'Default', 'width': 'Default', 'language': 'en',
    'reduce_motion': False, 'splash': True, 'sticky_header': True,
    'header': list(HEADER_ITEMS), 'res_mode': resources.DEFAULT, 'mode_accent': True,
    'sound': True, 'volume': 'Normal',
}
_ENUMS = {'theme': THEMES, 'accent': list(ACCENTS) + ['Custom'], 'shape': SHAPES, 'text': TEXT_SIZES,
          'font': FONTS, 'width': WIDTHS, 'language': list(i18n.LANGUAGES), 'res_mode': list(resources.ORDER),
          'volume': ['Soft', 'Normal', 'Loud']}
_BOOLS = ('reduce_motion', 'splash', 'sticky_header', 'mode_accent', 'sound')
_HEX = re.compile(r'^#[0-9a-fA-F]{6}$')
FILE_NAME = 'ui_settings.json'
MAX_BYTES = 8192


def sanitize(raw) -> dict:
    """Any input -> a complete, valid settings dict (unknown keys dropped, bad values reset to default)."""
    out = json.loads(json.dumps(DEFAULTS))
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = {}
    if not isinstance(raw, dict):
        return out
    for k, allowed in _ENUMS.items():
        if raw.get(k) in allowed:
            out[k] = raw[k]
    for k in _BOOLS:
        if isinstance(raw.get(k), bool):
            out[k] = raw[k]
    ca = raw.get('custom_accent')
    if isinstance(ca, str) and _HEX.match(ca):
        out['custom_accent'] = ca.upper()
    hdr = raw.get('header')
    if isinstance(hdr, list):
        keep = set(hdr)
        if keep == set(_LEGACY_HEADER):                 # saved before v2.2 with everything ticked: show the new items too
            keep |= {'Disk activity', 'Resource mode'}
        out['header'] = [h for h in HEADER_ITEMS if h in keep]
    if 'mode_accent' not in raw and raw.get('accent') not in (None, 'Indigo'):
        out['mode_accent'] = False                      # someone who picked their own colour keeps it after upgrading
    return out


def path_for(data_dir) -> Path:
    return Path(data_dir) / FILE_NAME


def load(data_dir) -> dict:
    try:
        p = path_for(data_dir)
        if p.is_file() and p.stat().st_size <= MAX_BYTES:
            return sanitize(p.read_text(encoding='utf-8'))
    except Exception:
        pass
    return sanitize({})


def save(data_dir, raw) -> dict:
    """Validate and write atomically. Never raises (a read-only folder must not break the UI)."""
    s = sanitize(raw)
    try:
        p = path_for(data_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix='.ui_settings_', suffix='.tmp')
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(s, f, indent=1)
        os.replace(tmp, p)
    except Exception:
        pass
    return s


def patch(data_dir, **changes) -> dict:
    """Change a few saved settings without touching the rest."""
    cur = load(data_dir)
    cur.update(changes)
    return save(data_dir, cur)


_JS = r"""
(function(){
  if (window.mbSettings) return;
  var KEY='mb-settings-v1', D=__DEFAULTS__, ACC=__ACCENTS__, ENUMS=__ENUMS__, HDR=__HDR__, LEG=__LEGACY__, MODEACC=__MODEACC__;
  var HEX=/^#[0-9a-fA-F]{6}$/;
  function clean(r){
    var o=JSON.parse(JSON.stringify(D)); if(!r||typeof r!=='object') return o;
    Object.keys(ENUMS).forEach(function(k){ if(ENUMS[k].indexOf(r[k])>=0) o[k]=r[k]; });
    ['reduce_motion','splash','sticky_header','mode_accent','sound'].forEach(function(k){ if(typeof r[k]==='boolean') o[k]=r[k]; });
    if(typeof r.custom_accent==='string'&&HEX.test(r.custom_accent)) o.custom_accent=r.custom_accent.toUpperCase();
    if(Array.isArray(r.header)){
      var keep=r.header.slice();
      if(keep.length===LEG.length&&LEG.every(function(h){return keep.indexOf(h)>=0;})) keep=keep.concat(['Disk activity','Resource mode']);
      o.header=HDR.filter(function(h){return keep.indexOf(h)>=0;});
    }
    if(typeof r.mode_accent!=='boolean'&&r.accent&&r.accent!=='Indigo') o.mode_accent=false;
    return o;
  }
  function stored(){ try{ var v=localStorage.getItem(KEY); return v?JSON.parse(v):null; }catch(e){ return null; } }
  function persist(s){ try{ localStorage.setItem(KEY, JSON.stringify(s)); }catch(e){} }
  var S=clean(stored());
  var HIDE={'Status':'status','Warm-up notice':'warm','RAM':'ram','CPU':'cpu','GPU memory':'vram','GPU load':'gpu',
            'Stop button':'#mb-header-stop','Quit button':'#mb-quit','Tagline':'.mb-brand-sub','Disk activity':'disk','Resource mode':'.mb-resmode'};
  var SHAPE={Sharp:[4,3,3,4],Default:[16,11,10,8],Round:[24,16,16,14]};     // card, small, input, button radius
  var TEXTS={Small:[.92,'12px'],Default:[1,'14px'],Large:[1.1,'16px']};
  var FONT={System:'system-ui,-apple-system,"Segoe UI",Roboto,sans-serif',Serif:'Georgia,"Times New Roman",serif',
            Monospace:'"Cascadia Code",Consolas,ui-monospace,monospace'};
  var WIDTH={Narrow:'1040px',Default:'1280px',Wide:'1560px',Full:'100%'};
  function accentHex(s){ if(s.mode_accent&&MODEACC[s.res_mode]) return MODEACC[s.res_mode]; return s.accent==='Custom'?s.custom_accent:(ACC[s.accent]||ACC.Indigo); }
  function css(s){
    var a=accentHex(s), sh=SHAPE[s.shape]||SHAPE.Default, tx=TEXTS[s.text]||TEXTS.Default, o=[];
    var tok=function(dark){
      return '--mb-accent:'+a+';--mb-accent-2:color-mix(in srgb,'+a+' 70%,white);--mb-accent-hover:color-mix(in srgb,'+a+' '+(dark?'80%,white':'85%,black')+');'
        +'--mb-accent-soft:'+(dark?'color-mix(in srgb,'+a+' 20%,transparent)':'color-mix(in srgb,'+a+' 11%,white)')+';'
        +'--mb-accent-text:color-mix(in srgb,'+a+' '+(dark?'55%,white':'78%,black')+');'
        +'--color-accent:'+a+';--color-accent-soft:var(--mb-accent-soft);--slider-color:'+a+';--loader-color:'+a+';--border-color-accent:'+a+';'
        +'--checkbox-background-color-selected:'+a+';--checkbox-border-color-selected:'+a+';--checkbox-border-color-focus:'+a+';'
        +'--checkbox-border-color-hover:'+a+';--checkbox-background-color-hover:var(--mb-accent-soft);--checkbox-background-color-focus:var(--mb-accent-soft);'
        +'--input-border-color-focus:'+a+';--button-primary-background-fill:'+a+';--button-primary-background-fill-hover:var(--mb-accent-hover);'
        +'--link-text-color:var(--mb-accent-text);--link-text-color-hover:var(--mb-accent-hover);--link-text-color-active:var(--mb-accent-hover);--link-text-color-visited:var(--mb-accent-text);'
        +accentScale(a);
    };
    // Gradio's own palette (used by components that read --primary-NNN directly, e.g. the colour picker's buttons).
    function accentScale(a){
      var m={50:'8% ,white',100:'16%,white',200:'32%,white',300:'52%,white',400:'76%,white',500:'100%,white',600:'88%,black',700:'72%,black',800:'56%,black',900:'42%,black',950:'30%,black'};
      return Object.keys(m).map(function(k){ var q=m[k].replace(/\s/g,'').split(','); return '--primary-'+k+':color-mix(in srgb,'+a+' '+q[0]+','+q[1]+');'; }).join('');
    }
    var common='--mb-radius:'+sh[0]+'px;--mb-radius-sm:'+sh[1]+'px;--input-radius:'+sh[2]+'px;'
      +'--button-large-radius:'+sh[3]+'px;--button-small-radius:'+sh[3]+'px;'
      +'--text-md:'+tx[1]+';--input-text-size:'+tx[1]+';'
      +'--block-title-text-size:calc('+tx[1]+' - 1px);--block-info-text-size:calc('+tx[1]+' - 2px);'
      +'--text-sm:calc('+tx[1]+' - 2px);--text-xs:calc('+tx[1]+' - 3px);--text-lg:calc('+tx[1]+' + 2px);';
    if(FONT[s.font]) common+='--font:'+FONT[s.font]+';--font-mono:'+FONT.Monospace+';';
    // Gradio re-scopes the theme CSS under ".gradio-container-X .contain", which re-declares every --mb-* token on that inner
    // element. So the overrides go on all of those levels (plus html/body, for dialogs that live outside the container) and are
    // !important, otherwise the colour would change only around the edges of the app.
    var imp=function(t){ return t.replace(/;\s*$/,'').split(';').map(function(d){ return d+' !important'; }).join(';')+';'; };
    var LIGHT='html,html body,html body .gradio-container,html body .gradio-container .contain';
    var DARK='html.dark,html.dark body,body.dark,html.dark body .gradio-container,html.dark body .gradio-container .contain,body.dark .gradio-container,body.dark .gradio-container .contain';
    o.push(LIGHT+'{'+imp(tok(false)+common)+'}');
    o.push(DARK+'{'+imp(tok(true))+'}');
    o.push('html body .gradio-container{max-width:'+WIDTH[s.width]+'!important;'+(tx[0]!==1?'font-size:'+(tx[0]*100)+'%;':'')+'}');
    if(FONT[s.font]) o.push('html body,html body .gradio-container,html body .gradio-container button,html body .gradio-container input,html body .gradio-container textarea{font-family:'+FONT[s.font]+'}');
    HDR.forEach(function(h){
      if(s.header.indexOf(h)>=0) return; var t=HIDE[h];
      o.push(t.charAt(0)==='#'||t.charAt(0)==='.' ? 'html body '+t+'{display:none!important}' : 'html body [data-chip="'+t+'"]{display:none!important}');
    });
    if(!s.sticky_header) o.push('html body .mb-header{position:static!important}');
    if(s.reduce_motion||s.res_mode==='eco') o.push('html body *,html body *::before,html body *::after{animation-duration:.001ms!important;animation-iteration-count:1!important;transition-duration:.001ms!important;scroll-behavior:auto!important}');
    return o.join('\n');
  }
  var mq=window.matchMedia?matchMedia('(prefers-color-scheme: dark)'):null, swT=0;
  function wantDark(){ return S.theme==='Dark'||(S.theme==='System'&&!!(mq&&mq.matches)); }
  function theme(animate){
    var d=wantDark(), r=document.documentElement, b=document.body;
    if(animate&&!S.reduce_motion){ r.classList.add('mb-theme-switching'); clearTimeout(swT); swT=setTimeout(function(){r.classList.remove('mb-theme-switching');},450); }
    r.classList.toggle('dark',d); r.classList.toggle('light',!d); r.style.colorScheme=d?'dark':'light';
    if(b) b.classList.toggle('dark',d);
  }
  function styleEl(){
    var e=document.getElementById('mb-user-style');
    if(!e){ e=document.createElement('style'); e.id='mb-user-style'; (document.head||document.documentElement).appendChild(e); }
    return e;
  }
  function apply(animate){
    styleEl().textContent=css(S); theme(animate);
    try{ document.documentElement.setAttribute('data-mb-splash', S.splash?'1':'0'); document.documentElement.setAttribute('data-mb-mode', S.res_mode); }catch(e){}
    try{ if(window.mbI18n&&window.mbI18n.get()!==S.language) window.mbI18n.set(S.language); }catch(e){}
  }
  // Gradio sets its own dark/light class when it mounts; keep ours authoritative.
  function guard(){
    if(!document.body||window.__mbThemeGuard) return; window.__mbThemeGuard=1;
    var mo=new MutationObserver(function(){
      var d=wantDark(); if(document.body.classList.contains('dark')!==d||document.documentElement.classList.contains('dark')!==d) theme(false);
    });
    mo.observe(document.body,{attributes:true,attributeFilter:['class']});
    mo.observe(document.documentElement,{attributes:true,attributeFilter:['class']});
  }
  if(mq&&mq.addEventListener) mq.addEventListener('change',function(){ if(S.theme==='System') theme(true); });
  apply(false); guard();
  document.addEventListener('DOMContentLoaded',function(){ apply(false); guard(); });
  window.addEventListener('load',function(){ theme(false); });
  function toForm(){
    return [S.theme,S.accent,S.custom_accent,S.shape,S.text,S.font,S.width,S.header.slice(),S.sticky_header,S.reduce_motion,S.splash,S.language,S.mode_accent,S.sound,S.volume];
  }
  window.mbSettings={
    get:function(){return S;}, toForm:toForm,
    fromForm:function(v){
      var prev=S.theme;
      S=clean({theme:v[0],accent:v[1],custom_accent:v[2],shape:v[3],text:v[4],font:v[5],width:v[6],header:v[7],
               sticky_header:v[8],reduce_motion:v[9],splash:v[10],language:v[11],mode_accent:v[12],sound:v[13],volume:v[14],res_mode:S.res_mode});
      persist(S); apply(prev!==S.theme); return JSON.stringify(S);
    },
    // resource mode: changed from the header or the Settings card; the page and the server keep the same value
    setMode:function(m){ if(ENUMS.res_mode.indexOf(m)<0) return S.res_mode; S.res_mode=m; persist(S); apply(false); return m; },
    getMode:function(){ return S.res_mode; },
    // first load: no local copy (new browser / new Colab URL) -> adopt the server's copy
    adopt:function(json){
      if(stored()===null&&json){ try{ S=clean(JSON.parse(json)); persist(S); apply(false); }catch(e){} }
      return toForm();
    },
    reset:function(){ var keepMode=S.res_mode; S=clean(null); S.res_mode=keepMode; try{localStorage.removeItem(KEY);}catch(e){} apply(true); return toForm().concat([JSON.stringify(S)]); }
  };
})();
"""

_CSS = """
html.mb-theme-switching, html.mb-theme-switching *, html.mb-theme-switching *::before, html.mb-theme-switching *::after {
  transition: background-color .3s ease, border-color .3s ease, color .3s ease, fill .3s ease, box-shadow .3s ease !important; }
"""


# Layout helpers that CSS alone cannot do:
#  * a sticky column taller than the window can never be scrolled to its end -> un-stick it while it is that tall;
#  * activity logs follow new output only while the reader is at the bottom (Gradio's own autoscroll yanks the view back
#    down on every update, so scrolling up to read earlier lines was impossible while a job ran).
_LAYOUT_JS = r"""
(function(){
  if(window.__mbLayout) return; window.__mbLayout=1;
  var seen=new WeakMap();
  function stick(){
    var vh=window.innerHeight;
    document.querySelectorAll('.mb-sticky').forEach(function(el){
      var tall=el.scrollHeight>vh-100;
      if(window.innerWidth>980) el.classList.toggle('mb-unstick',tall);
    });
  }
  function logs(){
    document.querySelectorAll('.mb-log textarea').forEach(function(t){
      var st=seen.get(t);
      if(!st){ st={len:t.value.length,stuck:true}; seen.set(t,st);
        t.addEventListener('scroll',function(){ st.stuck=(t.scrollHeight-t.scrollTop-t.clientHeight)<28; },{passive:true}); }
      if(t.value.length!==st.len){ st.len=t.value.length; if(st.stuck) t.scrollTop=t.scrollHeight; }
    });
  }
  // No browser context menu anywhere in the app (also blocks the long-press menu on touch screens).
  document.addEventListener('contextmenu',function(e){ e.preventDefault(); },true);

  /* Number boxes next to sliders: never leave them blank, out of range or off-step. */
  (function(){
    var good = new WeakMap();
    function num(t){ return t && t.tagName === 'INPUT' && t.type === 'number' ? t : null; }
    function fix(el){
      var min = parseFloat(el.min), max = parseFloat(el.max), step = parseFloat(el.step);
      var v = parseFloat(el.value);
      if (isNaN(v)) { v = good.has(el) ? good.get(el) : (isNaN(min) ? 0 : Math.max(min, Math.min(0, max))); }
      if (!isNaN(min)) v = Math.max(min, v);
      if (!isNaN(max)) v = Math.min(max, v);
      if (step > 0 && !isNaN(step)) {
        var base = isNaN(min) ? 0 : min;
        v = base + Math.round((v - base) / step) * step;
        var dec = (String(step).split('.')[1] || '').length;
        v = parseFloat(v.toFixed(dec));
      }
      if (!isNaN(max)) v = Math.min(max, v);
      if (String(v) !== el.value) {
        el.value = String(v);
        el.dispatchEvent(new Event('input', {bubbles: true}));
        el.dispatchEvent(new Event('change', {bubbles: true}));
      }
      good.set(el, v);
    }
    document.addEventListener('focusin', function(e){ var el = num(e.target); if (el && !isNaN(parseFloat(el.value))) good.set(el, parseFloat(el.value)); }, true);
    document.addEventListener('blur', function(e){ var el = num(e.target); if (el) fix(el); }, true);
    document.addEventListener('input', function(e){ var el = num(e.target); if (el && !isNaN(parseFloat(el.value))) good.set(el, parseFloat(el.value)); }, true);
    document.addEventListener('keydown', function(e){ var el = num(e.target); if (el && e.key === 'Enter') fix(el); }, true);
  })();
  setInterval(function(){ stick(); logs(); },400);
  addEventListener('resize',stick);
})();
"""


def head_html() -> str:
    js = (_JS.replace('__DEFAULTS__', json.dumps(DEFAULTS)).replace('__ACCENTS__', json.dumps(ACCENTS))
          .replace('__ENUMS__', json.dumps({k: v for k, v in _ENUMS.items()})).replace('__HDR__', json.dumps(HEADER_ITEMS))
          .replace('__LEGACY__', json.dumps(_LEGACY_HEADER)).replace('__MODEACC__', json.dumps(resources.ACCENTS)))
    return (f'<style id="mb-settings-css">{_CSS}</style><script id="mb-settings-js">{js}</script>'
            f'<script id="mb-layout-js">{_LAYOUT_JS}</script>')
