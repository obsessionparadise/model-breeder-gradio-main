"""Notification sound (v3.0). Model Breeder's own chime, synthesised in the browser with Web Audio, so there is no
audio file to ship or license. It plays when a notification (toast) appears:

  success / info  two interwoven rising strands (the "helix"), ending on one bright note
  warning         two soft equal knocks
  error           a falling pair

The on/off switch and volume live in Settings (settings.py: 'sound', 'volume'). Browsers only allow sound after the
page has been clicked or typed in once, which using the app does anyway.
"""

_JS = r"""
(function(){
  if(window.mbSound) return;
  var ctx=null, last={}, VOL={Soft:0.08,Normal:0.18,Loud:0.34};
  function prefs(){ try{ return window.mbSettings.get(); }catch(e){ return {sound:true,volume:'Normal'}; } }
  function audio(){
    var A=window.AudioContext||window.webkitAudioContext; if(!A) return null;
    if(!ctx){ try{ ctx=new A(); }catch(e){ return null; } }
    if(ctx.state==='suspended'){ try{ ctx.resume(); }catch(e){} }
    return ctx;
  }
  // one note: frequency, start offset (s), length (s), wave, relative level
  function note(c,out,f,at,len,type,level){
    var o=c.createOscillator(), g=c.createGain(), t=c.currentTime+0.02+at;
    o.type=type||'sine'; o.frequency.setValueAtTime(f,t);
    g.gain.setValueAtTime(0.0001,t);
    g.gain.exponentialRampToValueAtTime(level||1,t+0.015);
    g.gain.exponentialRampToValueAtTime(0.0001,t+len);
    o.connect(g); g.connect(out); o.start(t); o.stop(t+len+0.05);
  }
  var TUNES={
    success:function(c,o){
      [[523.25,0],[659.25,.09],[783.99,.18]].forEach(function(n){ note(c,o,n[0],n[1],.22,'sine',.8); });
      [[783.99,.045],[587.33,.135],[523.25,.225]].forEach(function(n){ note(c,o,n[0]/2,n[1],.22,'triangle',.45); });
      note(c,o,1046.5,.30,.55,'sine',.9);
    },
    warning:function(c,o){ note(c,o,440,0,.2,'triangle',.9); note(c,o,440,.22,.28,'triangle',.9); },
    error:function(c,o){ note(c,o,392,0,.25,'triangle',.9); note(c,o,261.63,.2,.5,'triangle',1); }
  };
  function play(kind, force){
    var p=prefs(); if(!force&&p.sound===false) return false;
    kind=TUNES[kind]?kind:'success';
    var now=Date.now(); if(!force&&now-(last[kind]||0)<900) return false;   // a burst of toasts is one chime
    var c=audio(); if(!c) return false;
    last[kind]=now;
    var out=c.createGain(); out.gain.value=VOL[p.volume]||VOL.Normal; out.connect(c.destination);
    TUNES[kind](c,out);
    return true;
  }
  window.mbSound={play:play};
  ['pointerdown','keydown'].forEach(function(ev){ addEventListener(ev,function(){ if(prefs().sound!==false) audio(); },{capture:true,passive:true}); });
  var seen=new WeakSet();
  function kindOf(el){
    var s=(el.className||'')+' '+(el.getAttribute('data-testid')||'');
    return /error/i.test(s)?'error':/warn/i.test(s)?'warning':'success';
  }
  function scan(node){
    if(!node||node.nodeType!==1) return;
    var list=[];
    if(node.matches('[data-testid="toast-body"]')) list.push(node);
    node.querySelectorAll('[data-testid="toast-body"]').forEach(function(x){ list.push(x); });
    list.forEach(function(el){ if(seen.has(el)) return; seen.add(el); play(kindOf(el)); });
  }
  function watch(){
    if(!document.body) return;
    new MutationObserver(function(ms){ ms.forEach(function(m){ m.addedNodes.forEach(scan); }); })
      .observe(document.body,{childList:true,subtree:true});
    document.addEventListener('click',function(e){
      if(e.target&&e.target.closest&&e.target.closest('.mb-sound-test')) play('success',true);
    });
  }
  if(document.body) watch(); else document.addEventListener('DOMContentLoaded',watch);
})();
"""


def head_html() -> str:
    return f'<script id="mb-sound-js">{_JS}</script>'
