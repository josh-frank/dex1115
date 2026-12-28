document.head.insertAdjacentHTML('beforeend',`<style>
body{margin:0;padding:1rem 1.5rem;background:#e9eee8;color:#182c3a;font:15px/1.5 "IBM Plex Sans",system-ui,sans-serif}
nav{display:flex;gap:1.25rem;align-items:baseline;flex-wrap:wrap;border-bottom:2px solid #182c3a;padding-bottom:.5rem;margin-bottom:1rem}
nav b{font-size:1.4rem}a{color:inherit}button,input,select{font:inherit;padding:.25rem .6rem}
canvas{display:block;width:100%;background:#fbfcf8;border:1px solid #9db3a6;touch-action:none}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:.75rem}
.card{border:0;border-top:4px solid #999;background:#fbfcf8;text-align:left;cursor:pointer;color:inherit}
.yes{border-color:#1f7a55}.no{border-color:#b4432f}dialog{width:min(900px,92vw)}</style>`);
document.body.insertAdjacentHTML('afterbegin','<nav><b>dex1115</b><a href="/read.html">Reads</a><a href="/train.html">Train</a><a href="/run.html">Run</a><label>Profile <input id="who" list="whos" size="12"><datalist id="whos"></datalist></label><span id="msg" role="status"></span></nav>');
const $=id=>document.getElementById(id), say=t=>$('msg').textContent=t;
async function api(path,body){
  const r=await fetch(path,body&&{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j=await r.json();if(!r.ok){say(j.error||'Request failed');throw Error(j.error)}return j;
}
async function initProfile(load){
  const list=await api('/api/profiles');$('whos').innerHTML=list.map(p=>`<option value="${p.replace(/[^\w-]/g,'')}">`).join('');
  $('who').value=new URLSearchParams(location.search).get('who')||list[0]||'anon';
  $('who').onchange=load;load();
}
function parseSRT(text){
  const samples=[],rel={};
  for(const b of text.replace(/\r/g,'').split('\n\n')){
    const [,time,v]=b.trim().split('\n');if(!v||!/^\d\d:/.test(time))continue;
    const [h,m,s]=time.split(' --> ')[0].replace(',','.').split(':'),t=h*3600+m*60+ +s;
    const r=v.match(/^\[round (\d+) \w released/);
    if(r)(rel[r[1]]??=[]).push(t);else if(v==='OPEN')samples.push([t,null]);else if(!isNaN(v))samples.push([t,+v]);
  }
  samples.sort((a,b)=>a[0]-b[0]);
  return {samples,rounds:Object.values(rel).map(r=>({a:Math.min(...r),b:Math.max(...r)+6}))};
}
function draw(cv,samples,wins,v0,v1){
  const W=cv.width=cv.clientWidth,H=cv.height=cv.clientHeight,c=cv.getContext('2d'),x=t=>(t-v0)/(v1-v0)*W;
  for(const w of wins){
    c.fillStyle={yes:'#1f7a5530',no:'#b4432f30',flag:'#e0a10050'}[w.answer]||'#182c3a14';
    c.fillRect(x(w.a),0,x(w.b)-x(w.a),H);c.fillStyle='#182c3a';if(w.label)c.fillText(w.label,x(w.a)+3,12);
  }
  // g is in microsiemens; plot resistance (kΩ), so a fall in ohms goes down
  const vis=samples.filter(s=>s[0]>=v0&&s[0]<=v1).map(([t,g])=>[t,g>0?1000/g:null]),vals=vis.map(s=>s[1]).filter(v=>v!==null);
  const lo=vals.reduce((a,b)=>Math.min(a,b),Infinity),hi=vals.reduce((a,b)=>Math.max(a,b),-Infinity),span=hi-lo||1;
  c.strokeStyle='#1d4f8c';c.lineWidth=1.5;c.beginPath();let pen=false;
  for(const [t,v] of vis){if(v===null){pen=false;continue}c[pen?'lineTo':'moveTo'](x(t),H-6-(v-lo)/span*(H-22));pen=true}
  c.stroke();
}
function viewer(cv,get,onDrag){ // scroll zooms, shift+scroll pans, drag selects
  const s={v0:0,v1:60,sel:null,from:null};
  const time=e=>s.v0+e.offsetX/cv.clientWidth*(s.v1-s.v0);
  s.paint=()=>{const g=get();draw(cv,g.samples,s.sel?[...g.wins,s.sel]:g.wins,s.v0,s.v1)};
  cv.onpointerdown=e=>{s.from=time(e);cv.setPointerCapture(e.pointerId)};
  cv.onpointermove=e=>{if(s.from===null)return;const t=time(e);s.sel={a:Math.min(s.from,t),b:Math.max(s.from,t),label:'selected'};s.paint()};
  cv.onpointerup=()=>{s.from=null;if(s.sel&&s.sel.b-s.sel.a<1)s.sel=null;s.paint();onDrag&&onDrag(s.sel)};
  cv.onwheel=e=>{e.preventDefault();const d=s.v1-s.v0,t=time(e),k=e.deltaY>0?1.15:1/1.15;
    if(e.shiftKey){const m=(e.deltaY||e.deltaX)/1000*d;s.v0+=m;s.v1+=m}else{s.v0=t-(t-s.v0)*k;s.v1=t+(s.v1-t)*k}s.paint()};
  return s;
}
// where a saved window sits in its SRT file, even after its edges were edited
const inSession=r=>{const from=r.origin-Math.min(15,r.origin);return {a:from+r.window[0],b:from+r.window[1],answer:r.answer}};
