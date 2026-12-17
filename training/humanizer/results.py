"""Build a private, offline side-by-side review from a V2 export."""
import argparse
import json
from pathlib import Path


PAGE = """<!doctype html>
<html lang=en>
<meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<meta http-equiv=Content-Security-Policy content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Verity · English editor results</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f8f8f4;color:#182724;font:15px/1.5 system-ui,sans-serif}
main{max-width:1130px;margin:auto;padding:28px clamp(16px,4vw,60px) 48px}
header,nav,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-bottom:1px solid #bcc5be;padding-bottom:16px}strong{font-size:19px;letter-spacing:-.5px}
.small,h2{font:600 11px/1.4 ui-monospace,monospace;letter-spacing:1.25px;text-transform:uppercase;color:#465d56}
h1{font:normal clamp(34px,5vw,54px)/1.08 Georgia,serif;letter-spacing:-1.6px;margin:28px 0 10px}
p{color:#475955;max-width:72ch}button,select{font:inherit;color:inherit;background:#fff;border:1px solid #b8c3bb;border-radius:7px;padding:9px 12px;cursor:pointer;max-width:100%}
button:hover,button:focus-visible{border-color:#175f49}button:disabled{opacity:.5}
#next{color:#fff;background:#174d3a;border-color:#174d3a}
nav{margin:24px 0 12px}.navset{display:flex;align-items:center;gap:9px}
article,summary,details{min-width:0}section{margin-top:18px}
article{padding:20px 22px;background:#fff;border:1px solid #d4dbd6;border-radius:10px;overflow-wrap:anywhere}
label{display:flex;align-items:center;gap:6px;font-size:14px}
h2{margin:0}#source{background:#ebeee8;border-color:transparent}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}
.prose{font:20px/1.5 Georgia,serif;white-space:pre-wrap;overflow-wrap:anywhere;margin:14px 0}
#right{border-top:3px solid #19795a}#left{border-top:3px solid #94a49a}
.note{color:#52645f;font-size:13px}.flag{color:#934914}.ticks{display:flex;gap:18px;flex-wrap:wrap}
summary{cursor:pointer;font-size:14px;font-weight:600;color:#175a43}
footer{border-top:1px solid #c9d4ce;margin-top:28px;font-size:12px;color:#54655e;padding-top:12px}
#facts{font-size:14px;color:#34554a;margin-top:12px}
@media(max-width:680px){.grid{grid-template-columns:1fr}article{padding:16px}.prose{font-size:18px}main{padding-top:15px}nav{margin-top:14px}}
</style>
<main>
<header><strong>Verity</strong><span class=small>English editor &nbsp; / &nbsp; Evaluation</span></header>
<h1>Compare the rewrites</h1>
<p id=facts></p>
<nav><select id=filter aria-label="Choose evaluation set">
<option value=edit>Wordy passages</option><option value=keep>Already clear</option><option value=external>New CoEdIT references</option><option value=legacy>Prior test set</option><option value=wins>Only V2 passed the edit check</option><option value=losses>Only V1 passed the edit check</option><option value=warnings>V2 flagged for review</option><option value=all>Every example</option></select>
<div class=navset><button id=prev>Previous</button><span id=position aria-live=polite></span><button id=next>Next</button></div></nav>
<div class=row><label>Compare with <select id=base><option value=v1_default>V1 · 65%</option><option value=v1_full>V1 · 100%</option></select></label>
<label>V2 strength <select id=version><option value=v2>100%</option><option value=v2_reduced>65% (exploratory)</option></select></label>
<label><input type=checkbox id=raw>Show raw model output</label></div>
<section id=content>
<article id=source><div class=row><h2>Original passage</h2><span class=note id=kind></span></div><div class=prose id=text></div><span id=target class=note></span></article>
<div class=grid>
<article id=left><h2 id=lab></h2><div class=prose id=old></div><span class=note id=oldnote></span></article>
<article id=right><h2 id=variant>V2 · 100%</h2><div class=prose id=new></div><span class=note id=newnote></span></article>
</div>
<details><summary>Show the reference edit</summary><div class=prose id=ref></div></details>
</section>
<footer>The edit check requires removing the target phrase, passing the safeguards and matching some reference word changes. It cannot establish factual accuracy or human preference. The scores use the accepted output. Raw output shows the text before safeguards.</footer>
</main>
<script id=dataset type=application/json>__DATA__</script>
<script>
const el=id=>document.getElementById(id), dataset=JSON.parse(el('dataset').textContent)
let rows=dataset
if(!dataset[0].v2_reduced)el('version').lastElementChild.remove()
const win=v=>v.removed && v.issues.length===0 && v.edit_f1>=0.25
let pos=0,items=[],prior='v1_default'
function describe(r,v,id){
 const msg=[]
 if(v.issues.length)msg.push('Check '+v.issues.join(', '))
 if(v.nli_min<0.5)msg.push('Review meaning')
 if(!v.changed)msg.push('Original retained')
 else if(r.task==='edit')msg.push(win(v)?'Passed edit check':v.removed?'Partial edit':'Target phrase remains')
 else if(r.task==='keep')msg.push('Changed clear text')
 else msg.push('Reference edit F1 '+v.edit_f1.toFixed(2))
 el(id).textContent=msg.join(' · ')
 el(id).classList.toggle('flag',v.issues.length>0 || v.nli_min<0.5)
}
function render(){
 const r=items[pos]
 el('content').hidden=!r
 el('prev').disabled=pos<=0
 el('next').disabled=pos+1>=items.length
 el('position').textContent=r?(pos+1)+' / '+items.length:'No matches'
 if(!r)return
 el('text').textContent=r.src
 el('ref').textContent=r.tgt
 el('lab').textContent=el('base').selectedOptions[0].textContent
 el('kind').textContent={keep:'Clean control',edit:'Structural edit',external:'CoEdIT',legacy:'V1 test set'}[r.task]
 el('target').textContent=r.target?'Target phrase “'+r.target+'”':''
 const field=el('raw').checked?'raw':'output'
 el('old').textContent=r[prior][field]
 el('new').textContent=r.v2[field]
 describe(r,r[prior],'oldnote')
 describe(r,r.v2,'newnote')
}
function reset(){
 prior=el('base').value
 rows=dataset.map(r=>({...r,v2:r[el('version').value]}))
 el('variant').textContent='V2 · '+el('version').selectedOptions[0].textContent
 const f=el('filter').value, ed=rows.filter(r=>r.task==='edit'), clean=rows.filter(r=>r.task==='keep')
 const count=k=>ed.filter(r=>win(r[k])).length, kept=k=>clean.filter(r=>!r[k].changed).length
 el('facts').textContent='V2 passed the edit check on '+count('v2')+' of '+ed.length+' wordy passages. V1 passed on '+count(prior)+'. V2 left '+kept('v2')+' of '+clean.length+' clear passages unchanged, compared with '+kept(prior)+' for V1.'
 items=rows.filter(r=>f==='all'||r.task===f||f==='wins'&&r.task==='edit'&&win(r.v2)&&!win(r[prior])||f==='losses'&&r.task==='edit'&&!win(r.v2)&&win(r[prior])||f==='warnings'&&(r.v2.issues.length||r.v2.nli_min<0.5))
 pos=0;render()
}
el('next').onclick=()=>{pos++;render()}
el('prev').onclick=()=>{pos--;render()}
el('raw').onchange=render
el('filter').onchange=reset
el('base').onchange=reset
el('version').onchange=reset
reset()
</script></html>
"""


def build(folder):
    cases = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    extra = folder.parent / "v2-reduced.json"
    if extra.exists():
        more = json.loads(extra.read_text(encoding="utf-8"))["rows"]
        for original, new in zip(cases, more, strict=True):
            if any(new.get(k) != v for k, v in original.items()):
                raise ValueError("Additional cases do not match the training export")
            original["v2_reduced"] = new["v2_reduced"]
    data = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    dest = folder.parent / "compare.html"
    dest.write_text(PAGE.replace("__DATA__",data),encoding="utf-8")
    return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(build(parser.parse_args().directory))
