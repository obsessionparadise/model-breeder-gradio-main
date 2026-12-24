"""v3.0 Library: a bin icon on every file row (shown on hover / keyboard focus) with a one-time permission.

The first click asks once; after "Allow" later clicks delete straight away. The choice is kept in this browser only and
can be taken back from the Library tab. The page only sends "area|file name"; the server validates it
(delete_library_files), so nothing here is trusted as a path."""

_JS = r"""
<script>
(function(){
  var KEY='mb-oneclick-delete';
  function allowed(){ try{return localStorage.getItem(KEY)==='1';}catch(e){return false;} }
  function setAllowed(v){ try{ v?localStorage.setItem(KEY,'1'):localStorage.removeItem(KEY);}catch(e){} mark(); }
  function mark(){ document.documentElement.classList.toggle('mb-oneclick-on',allowed()); }
  function send(value){
    var box=document.querySelector('#mb-lib-one textarea, #mb-lib-one input');
    var btn=document.getElementById('mb-lib-one-btn');
    if(!box||!btn) return;
    var proto=box.tagName==='TEXTAREA'?HTMLTextAreaElement.prototype:HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto,'value').set.call(box,value);
    box.dispatchEvent(new Event('input',{bubbles:true}));
    setTimeout(function(){ btn.click(); },30);
  }
  document.addEventListener('click',function(ev){
    if(ev.target.closest && ev.target.closest('.mb-oneclick-off')){ setAllowed(false); return; }
    var b=ev.target.closest && ev.target.closest('.mb-file-del');
    if(!b) return;
    ev.preventDefault();
    var item=b.getAttribute('data-item');
    if(allowed()){ send(item); return; }
    var esc=window.mbDialog.esc;
    window.mbDialog.confirm({title:'Allow one-click delete?',danger:true,ok:'Allow and delete',cancel:'Cancel',
      html:'<p><b>'+esc(item.split('|').slice(1).join('|'))+'</b> will be permanently deleted.</p>'+
           '<p>If you allow it, the bin icons will delete files <b>immediately, without asking again</b>. '+
           'Deleted files cannot be recovered. You can switch this off again in the Library.</p>'})
      .then(function(ok){ if(ok){ setAllowed(true); send(item); } });
  });
  mark();
})();
</script>
"""


def head_html() -> str:
    return _JS
