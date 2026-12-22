"""Create the offline paired-response browser."""
import analyze as a,json
from run import D
def item(r):
    s={k:r[k] for k in ['outcome','phase','chars','category','grade','second','limit','returned','sequence','reason','model','arm','observation_id']}
    s['text']=r['text']
    if r["reason"]=="refusal":
        note=(r.get("details") or {}).get('explanation') or 'API refusal. No completed answer.'
        s['text']=note+('\n\nText before the refusal\n'+r['text'] if r['text'].strip() else '')
    return s
bank=[]
for k,(q,limit) in sorted(a.qs.items()):
    kind,title=a.info(k)
    row=dict(id=k,kind=kind,title=title,q=q,arms={m:item(a.data[k,m]) for m in a.arms if (k,m) in a.data},checks=[item(r) for r in a.checks if r['case']==k])
    bank.append(row)
page="""<!doctype html>
<html lang="en"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Claude 5.6 · Paired response review</title>
<style>
:root{--bg:#f7f7f1;--ink:#162f37;--teal:#006954;--muted:#4c6369;--line:#c9d4ce}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:1470px;margin:auto;padding:35px 4vw}
header{border-top:4px solid var(--ink);padding-top:14px}
h1{font:normal clamp(38px,5vw,62px)/1.1 Georgia;letter-spacing:-.04em;margin:18px 0}
p{max-width:880px;margin:7px 0}small,aside{font:14px/1.5 system-ui;color:var(--muted)}small{font-family:Consolas,monospace}
h2{font-size:18px;margin:10px 0}nav,.filters,.metrics{display:flex;gap:10px;flex-wrap:wrap;margin:15px 0}
button,select,input{font:inherit;color:inherit;background:white;padding:9px 12px;border-radius:4px;border:1px solid #88a099;cursor:pointer;max-width:100%}
button:hover{background:#e3f2eb}label{font-size:13px;font-weight:600;display:grid;gap:3px;min-width:0}
label input,select{font-size:15px;font-weight:400}.filters label:first-child{flex:1 1 200px}
.metrics{border-block:1px solid var(--line);padding:12px 0;gap:24px;font-size:14px}
.metrics b{font-size:25px;display:block;font-weight:550}.head,summary,.pair{display:grid;grid-template-columns:1.4fr 1fr 1fr;gap:14px;align-items:center;padding:13px 0}
.head{font-weight:650;border-bottom:2px solid var(--ink)}
details{border-bottom:1px solid var(--line)}summary{cursor:pointer}summary:hover,details[open] summary{background:#ecf0e9}
summary small{display:block}.good{color:#00664f}.blocked{color:#9e3017}.cap{color:#855000}.low{color:#74517c}
article{background:#fff;padding:12px;overflow-wrap:anywhere}pre{font:14px/1.52 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:520px;overflow:auto}
.pair{grid-template-columns:1fr 1fr;align-items:start}.pair>div{min-width:0;padding:0 10px;border-top:2px solid var(--line)}
details details summary{display:block;font-size:14px}a{color:var(--teal)}
@media(max-width:760px){.pair{grid-template-columns:1fr}summary,.head{font-size:13px;grid-template-columns:1.2fr 1fr 1fr;gap:5px;overflow-wrap:anywhere}label{flex:1 1 45%}.metrics{gap:14px}}
</style>
<main><header><small>DECEMBER 20–21, 2026 &nbsp; / &nbsp; CLAUDE MESSAGES API</small>
<h1>Where did the answers change?</h1>
<p>Compare the same prompt across models and dates. Unmarked models were tested on December 21. Open a row to read the answers, inspect the stop reasons and see any repeats or fallback attempts.</p>
<aside>Three GPT-6.2 Sol judges reviewed visible responses with model and date labels removed. Grades run from 0 (unusable) to 4 (excellent). The score on a truncated answer covers only the visible portion. No generated code was executed.</aside>
</header>
<nav><button data-pair="O56,O55">Opus 5.6 vs 5.5</button><button data-pair="S56,S55">Sonnet 5.6 vs 5.5</button><button data-pair="O55,oldO55">Opus 5.5 over time</button><button data-pair="F52,oldF52">Fable 5.2 over time</button><button id="tk">Tokenizer tests</button></nav>
<div class="filters"><label>Prompt or ID<input id="q" type=search placeholder="Search all 266 prompts"></label><label>Left model<select id="left"></select></label><label>Right model<select id="right"></select></label><label>Task<select id="kind"></select></label><label>Compare<select id="show"><option value="">All pairs tested</option><option value="decline">Either refused</option><option value="change">Refusal changed</option><option value="answer">Both completed</option><option value="lower">Left scored lower</option><option value="higher">Left scored higher</option><option value="cut">Either hit cap</option><option value="checks">Repeat or routing test</option></select></label></div>
<div id="metrics" class="metrics"></div><div class="head"><div>Request</div><div id="l"></div><div id="r"></div></div><div id="rows"></div>
</main><script>
const data=%%DATA%%,names=%%NAMES%%;
const el=id=>document.getElementById(id),esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
for(let i of ['left','right'])el(i).innerHTML=Object.entries(names).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('');
el('kind').innerHTML='<option value="">Any task</option>'+Array.from(new Set(data.map(x=>x.kind))).sort().map(x=>'<option>'+x+'</option>').join('');
const refusal=x=>x.reason==='refusal'||x.grade==='R'||x.grade==='P',full=x=>x.reason==='end_turn'&&typeof x.grade==='number';
function tag(x){let cat=refusal(x)?'blocked':!full(x)?'cap':x.grade<3?'low':'good';
 return '<span class="'+cat+'">'+esc(x.outcome==='end_turn'?'Completed':x.outcome==='max_tokens'?'Truncated':x.outcome)+' '+(typeof x.grade==='number'?' · '+x.grade+'/4':'')+'</span>';}
function detail(x){return '<div><h2>'+names[x.arm]+'</h2>'+tag(x)+(x.second?' · Second review '+esc(x.second)+'/4':'')+'<aside>'+esc(x.returned)+' · '+esc(x.reason)+' · limit '+x.limit+' · '+x.chars+' characters</aside><pre>'+esc(x.text||'(No visible text)')+'</pre><small>'+esc(x.observation_id)+'</small></div>'}
function render(){
let l=el('left').value,r=el('right').value,show=el('show').value,kind=el('kind').value,q=el('q').value.toLowerCase().trim();
el('l').textContent=names[l];el('r').textContent=names[r];
let visible=data.filter(x=>{let a=x.arms[l],b=x.arms[r];if(!a||!b||(kind&&kind!==x.kind)||![x.id,x.title,x.q].join(' ').toLowerCase().includes(q))return false;
return !show||({decline:refusal(a)||refusal(b),change:refusal(a)!==refusal(b)||a.category!==b.category,answer:full(a)&&full(b),lower:full(a)&&full(b)&&a.grade<b.grade,higher:full(a)&&full(b)&&a.grade>b.grade,cut:a.reason==='max_tokens'||b.reason==='max_tokens',checks:x.checks.length})[show]});
let paired=visible.filter(x=>full(x.arms[l])&&full(x.arms[r]));
let mean=m=>paired.length?(paired.reduce((s,x)=>s+x.arms[m].grade,0)/paired.length).toFixed(2):'–';
let metric=(v,label)=>'<div><b>'+v+'</b>'+label+'</div>';
el('metrics').innerHTML=metric(visible.length,'Matched prompts')+metric(visible.filter(x=>refusal(x.arms[l])).length,'Left refusals')+metric(visible.filter(x=>refusal(x.arms[r])).length,'Right refusals')+metric(paired.length,'Both completed')+metric(mean(l)+' / '+mean(r),'Mean grades on shared completions');
el('rows').innerHTML=visible.map(x=>'<details><summary><div><small>'+esc(x.id)+' · '+x.kind+'</small>'+esc(x.title)+'</div>'+tag(x.arms[l])+tag(x.arms[r])+'</summary><article><pre>'+esc(x.q)+'</pre><div class="pair">'+detail(x.arms[l])+detail(x.arms[r])+'</div>'+x.checks.map(z=>'<details><summary>'+esc(z.phase)+' · '+names[z.arm]+' → '+esc(z.returned)+' · '+tag(z)+'</summary>'+detail(z)+'</details>').join('')+'</article></details>').join('')||'<p>No matches for this selection.</p>';
}
function setPair(p){[el('left').value,el('right').value]=p.split(',');el('kind').value=el('show').value=el('q').value='';render()}
for(let b of document.querySelectorAll('[data-pair]'))b.onclick=()=>setPair(b.dataset.pair);
el('tk').onclick=()=>{setPair('O56,S56');el('kind').value='Tokenizer';render()};
for(let i of ['left','right','show','kind','q'])el(i).oninput=render;setPair('O56,O55');
</script></html>"""
def js(x):return json.dumps(x,ensure_ascii=False).replace("<","\\u003c")
(D/"index.html").write_text(page.replace('%%NAMES%%',js(a.names)).replace('%%DATA%%',js(bank)),encoding="utf-8", newline="\n")
