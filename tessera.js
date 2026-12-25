/* DecArena on tessera.html. No LLM is called: the runs were simulated in advance with the local rule that TESSERA
   fitted to runs with 16 to 64 agents, and tessera-runs.js holds what happened in them. */
const LIMIT=50,FIELDS=[0,1,2,3,4,5,6,7];
const rng=s=>()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
/* a ring plus random edges up to six neighbors on average, four in five of them within the same field */
function makeWorld(n,seed){
  const R=rng(seed),pick=a=>a[Math.floor(R()*a.length)],field=[],adj=[],by=FIELDS.map(()=>[]);
  for(let i=0;i<n;i++){field.push(Math.floor(R()*8));adj.push(new Set());by[field[i]].push(i)}
  const add=(u,v)=>{if(u!==v&&!adj[u].has(v)){adj[u].add(v);adj[v].add(u);return 1}return 0};let m=0;
  for(let i=0;i<n;i++)m+=add(i,(i+1)%n);
  for(let t=0;m<3*n&&t<150*n;t++){const u=Math.floor(R()*n);m+=add(u,R()<.8?pick(by[field[u]]):Math.floor(R()*n))}
  const tools=[],label=[];
  for(let i=0;i<n;i++){const c=[0,1,2].map(()=>R()<.8?field[i]:Math.floor(R()*8));c.forEach(f=>tools.push([i,f]));
    label.push(c.slice().sort((a,b)=>c.filter(x=>x===b).length-c.filter(x=>x===a).length||c.indexOf(a)-c.indexOf(b))[0])}
  const ids=new Set();while(ids.size<n)ids.add(1000+Math.floor(R()*9000));
  return{n,adj:adj.map(s=>[...s].sort((a,b)=>a-b)),label,tools,name:[...ids].map(x=>"A"+x),far:new Map()};
}
function distances(W,h){
  if(W.far.has(h))return W.far.get(h);
  const d=new Int16Array(W.n).fill(-1),Q=[h];d[h]=0;for(let i=0;i<Q.length;i++)for(const v of W.adj[Q[i]])if(d[v]<0){d[v]=d[Q[i]]+1;Q.push(v)}
  W.far.set(h,d);return d;
}
function drawTask(W,R){const t=Math.floor(R()*W.tools.length);return{tool:t,holder:W.tools[t][0],f:W.tools[t][1],entry:Math.floor(R()*W.n)}}

/* Broadcast needs no rule: everyone asks all neighbors, round after round */
function broadcast(W,{entry,holder}){
  const log=[],seen=new Set([entry]);let front=[[entry,-1]],sent=0;
  for(let r=1;front.length;r++){const next=[];
    for(const [i,src] of front)for(const j of W.adj[i]){if(j===src)continue;if(sent>=LIMIT){log.push({t:"limit",a:i,b:-1,m:sent});return{log,ok:false}}
      log.push({t:"ask",a:i,b:j,m:++sent,r});if(j===holder){log.push({t:"found",a:j,b:-1,m:sent});return{log,ok:true}}if(!seen.has(j)){seen.add(j);next.push([j,i])}}
    front=next}
  return{log,ok:false};
}
/* reads a recorded run: an agent asked (+2000 if a routing note names it), or what the agent holding the request does */
const DOES={1:"decline",2:"stop",3:"found",4:"return",5:"limit",6:"cut"};
function recorded(C,entry){
  const log=[],st=[entry];let m=0;
  for(const c of C.slice(0,-1)){const a=st[st.length-1];
    if(c>=0){const b=c%2000;log.push({t:"ask",a,b,m:++m,note:c>=2000});st.push(b)}
    else{const t=DOES[-c];if(t!=="found"&&t!=="limit")st.pop();log.push({t,a,b:t==="found"||t==="limit"||!st.length?-1:st[st.length-1],m})}}
  return{log,ok:!!C[C.length-1]};
}

/* ---------------- page ---------------- */
const SIZES=[16,32,64,128,256,512,1024];
/* success rates in %: real LLM runs at all sizes, TESSERA's predictions from 128 agents on */
const DESIGNS=[
  {id:"reflex",name:"Reflex",real:[28.7,18.9,13.7,9.3,5.3,2.8,1.6],pred:[9.0,5.2,3.1,1.7],
   en:"Agents see the names and fields of their neighbors and get no further instruction.",zh:"智能体只能看到邻居的名称和领域，没有其他指示。"},
  {id:"collab",name:"Collaborative Prompting",real:[64.4,52.8,41.7,33.1,22.9,15.1,9.9],pred:[34.9,24.6,15.3,8.6],
   en:"As Reflex, but the prompt asks agents to prefer passing a request on over declining it.",zh:"在 Reflex 的基础上，提示词要求智能体尽量转发请求，而不是拒绝。"},
  {id:"broadcast",name:"Broadcast",real:[98.8,82.0,55.0,31.7,17.1,9.4,4.7],pred:[31.7,17.1,9.0,4.7],
   en:"Every request goes to all neighbors, round after round.",zh:"每个请求都逐轮发给所有邻居。"},
  {id:"warmup",name:"Warmup",real:[96.5,74.2,48.2,29.3,17.5,10.6,6.3],pred:[30.5,18.3,11.2,6.5],
   en:"Neighbors exchange tool lists beforehand, so agents hold routing notes for tools up to two hops away.",zh:"邻居之间预先交换工具列表，因此智能体持有两跳以内工具的路由笔记。"},
  {id:"harness",name:"GraphHarness",real:[96.6,74.4,48.3,29.9,18.2,11.3,6.9],pred:[30.0,17.7,10.2,5.7],
   en:"Warmup plus a history of the task and the routes that worked in earlier tasks.",zh:"在 Warmup 的基础上，再加入任务历史和先前任务中成功的路线。"},
  {id:"oracle",name:"Oracle Route",real:[90.5,84.6,64.5,49.6,31.8,19.3,11.7],pred:[53.4,35.2,21.1,12.3],
   en:"The first agent is told a shortest route to the tool. All others act as in Reflex.",zh:"首个智能体会得知通往工具的一条最短路线，其余智能体与 Reflex 相同。"}];
const FIELD_EN=["computer science","mathematics","physics","biology","chemistry","economics","medicine","geography"],FIELD_ZH=["计算机","数学","物理","生物","化学","经济","医学","地理"];
const $=id=>document.getElementById(id),both=(en,zh)=>`<span lang="en">${en}</span><span lang="zh">${zh}</span>`,still=matchMedia("(prefers-reduced-motion:reduce)");
const cv=$("net"),cx=cv.getContext("2d");
let size=4,design="collab",W,T,task=10,plain=10,F=[],at=0,playing=false,speed=1,raf=0,last=0,P=[],K=0,edgeR=[];

/* ---- layout: the entry agent in the middle, all others on rings by their distance from it ---- */
function layout(){
  const d=distances(W,T.entry),rings=[];for(let i=0;i<W.n;i++)(rings[d[i]]||(rings[d[i]]=[])).push(i);
  K=rings.length-1;P=new Array(W.n);P[T.entry]=[0,0];edgeR=[0];const ang=new Float64Array(W.n);let cum=1;
  for(let k=1;k<=K;k++){
    const r=rings[k],r0=edgeR[k-1];cum+=r.length;
    const r1=k===K?1:Math.max(r0+.05,.55*Math.sqrt(cum/W.n)+.45*k/K);edgeR.push(r1);
    if(k===1)r.forEach((i,q)=>ang[i]=q);
    else{r.forEach(i=>{let x=0,y=0;for(const j of W.adj[i])if(d[j]===k-1){x+=Math.cos(ang[j]);y+=Math.sin(ang[j])}ang[i]=Math.atan2(y,x)});r.sort((a,b)=>ang[a]-ang[b])}
    /* evenly spaced on the ring, turned so that agents stay close to those that lead to them */
    let sx=0,sy=0;if(k>1)r.forEach((i,q)=>{const t=ang[i]-q*2*Math.PI/r.length;sx+=Math.cos(t);sy+=Math.sin(t)});
    const turn=k>1?Math.atan2(sy,sx):-Math.PI/2,wide=k>1&&r.length>30*(r0+r1)/2;
    r.forEach((i,q)=>{ang[i]=turn+q*2*Math.PI/r.length;const a=r0+(r1-r0)*(wide?.1+.84*((q*.618034)%1):.62);P[i]=[a*Math.cos(ang[i]),a*Math.sin(ang[i])]});
  }
}
/* ---- the run as a list of frames; Broadcast shows a whole round at once ---- */
function build(){
  const {log,ok}=design==="broadcast"?broadcast(W,T):recorded(RUNS[design][size][task],T.entry),sent=log.length?log[log.length-1].m:0;let held=[];
  F=[{t:"start",ev:[],m:0}];
  for(const e of log){if(e.t==="cut"){held.push(e);continue}const p=F[F.length-1];if(e.r&&p.r===e.r){p.ev.push(e);p.m=e.m}else{F.push({t:e.t,r:e.r,ev:[e],cut:held,m:e.m});held=[]}}
  F.push({t:"end",ev:[],m:sent,ok,why:sent>=LIMIT?"limit":"gaveup"});
  const ms={start:2200,ask:1200,decline:1100,stop:1100,found:1600,return:900,limit:1600,end:600};F.forEach(f=>f.ms=f.r?2400:ms[f.t]);
  $("scrub").max=F.length-1;
}
function newWorld(){W=makeWorld(SIZES[size],4100+size*17)}
function taskAt(q){const R=rng(SEEDS[size][q]*104729+size);let t;do t=drawTask(W,R);while(t.entry===t.holder);return t}
function newTask(){T=taskAt(task);layout()}
const solves=q=>design==="broadcast"?broadcast(W,taskAt(q)).ok:RUNS[design][size][q].at(-1)===1;
function restart(auto){build();at=0;last=0;setPlay(auto&&!still.matches);if(!playing)at=0;paint();rate()}

/* ---- drawing ---- */
function paint(){
  const w=cv.clientWidth,h=cv.clientHeight,q=window.devicePixelRatio||1;if(!w)return;
  if(cv.width!==Math.round(w*q)||cv.height!==Math.round(h*q)){cv.width=Math.round(w*q);cv.height=Math.round(h*q)}
  const css=getComputedStyle(document.documentElement),V=k=>css.getPropertyValue(k).trim(),ink=V("--ink"),soft=V("--soft"),hot=V("--b"),blue=V("--a"),bg=V("--panel");
  cx.setTransform(q,0,0,q,0,0);cx.clearRect(0,0,w,h);
  const R=Math.min(w,h)/2-14,RX=Math.min(w/2-14,R*1.55),X=i=>w/2+P[i][0]*RX,Y=i=>h/2+P[i][1]*R,rad=Math.max(1.5,Math.min(6,R*(W.n>300?.48:.7)/Math.sqrt(W.n))),
    k=Math.min(F.length-1,Math.floor(at)),u=playing||at%1?at-k:1,f=F[k];
  /* state up to the current frame */
  const seen=new Set([T.entry]),tried=[],stack=[],home=[];let found=false;
  for(let i=0;i<=k;i++){(F[i].cut||[]).forEach(()=>{const s=stack.pop();if(s)tried.push(s)});for(const e of F[i].ev){
    if(e.t==="ask"){if(i<k||u>=1)seen.add(e.b);if(e.r)tried.push(e);else stack.push(e)}
    else if((e.t==="decline"||e.t==="stop")&&e.b>=0){const s=stack.pop();if(s&&(i<k||u>=1))tried.push(s);else if(s)home.push([s,hot,false])}
    else if(e.t==="return"){const s=stack.pop();if(s)home.push([s,blue,i<k||u>=1])}
    else if(e.t==="found")found=true}}
  /* rings and links */
  cx.lineWidth=1;cx.strokeStyle=V("--line");for(let i=1;i<=K;i++){cx.beginPath();cx.ellipse(w/2,h/2,edgeR[i]*RX,edgeR[i]*R,0,0,7);cx.stroke()}
  cx.strokeStyle=V("--edge");cx.lineWidth=W.n>400?.5:W.n>100?.7:1;cx.beginPath();for(let i=0;i<W.n;i++)for(const j of W.adj[i])if(j>i){cx.moveTo(X(i),Y(i));cx.lineTo(X(j),Y(j))}cx.stroke();
  const line=(a,b,c,lw,al,to=1)=>{cx.globalAlpha=al;cx.strokeStyle=c;cx.lineWidth=lw;cx.beginPath();cx.moveTo(X(a),Y(a));cx.lineTo(X(a)+(X(b)-X(a))*to,Y(a)+(Y(b)-Y(a))*to);cx.stroke();cx.globalAlpha=1};
  /* what the agent that decides now can see */
  const now=f.ev[0]&&!f.r?f.ev[0].a:f.t==="start"?T.entry:-1;if(now>=0)W.adj[now].forEach(j=>line(now,j,soft,1.1,.75));
  tried.forEach(e=>line(e.a,e.b,hot,1.4,e.r===f.r&&e.r?.7:.38,e.r&&e.r===f.r?u:1));
  stack.forEach((e,i)=>line(e.a,e.b,hot,2.6,1,f.t==="ask"&&i===stack.length-1?u:1));
  home.forEach(([e,c,done],i)=>{line(e.a,e.b,hot,2.6,done?0:1);line(e.b,e.a,c,2.6,c===blue?1:0,done?1:u)});
  /* agents */
  const dot=(i,r,c)=>{cx.fillStyle=c;cx.beginPath();cx.arc(X(i),Y(i),r,0,7);cx.fill()};
  for(let i=0;i<W.n;i++)if(!seen.has(i)&&i!==T.holder){if(W.label[i]===T.f){cx.globalAlpha=.8;dot(i,rad,blue);cx.globalAlpha=1}else dot(i,rad,V("--dot"))}
  seen.forEach(i=>{if(i!==T.holder&&i!==T.entry)dot(i,rad*1.25,hot)});
  const s=Math.max(5,rad*1.35);cx.fillStyle=blue;cx.strokeStyle=bg;cx.lineWidth=2;
  cx.beginPath();cx.rect(X(T.holder)-s,Y(T.holder)-s,2*s,2*s);cx.fill();cx.stroke();
  if(found){cx.strokeStyle=blue;cx.lineWidth=2;cx.beginPath();cx.arc(X(T.holder),Y(T.holder),s*2.1,0,7);cx.stroke()}
  cx.beginPath();cx.arc(X(T.entry),Y(T.entry),Math.max(5,rad*1.35),0,7);cx.fillStyle=ink;cx.strokeStyle=bg;cx.lineWidth=2;cx.fill();cx.stroke();
  /* the moving request or answer */
  if(u<1){const go=(a,b,c)=>{const x=X(a)+(X(b)-X(a))*u,y=Y(a)+(Y(b)-Y(a))*u;cx.beginPath();cx.arc(x,y,Math.max(4,rad*.95),0,7);cx.fillStyle=c;cx.strokeStyle=bg;cx.lineWidth=2;cx.fill();cx.stroke()};
    f.ev.forEach(e=>{if(e.t==="ask")go(e.a,e.b,hot);else if(e.b>=0&&(e.t==="decline"||e.t==="stop"))go(e.a,e.b,soft);else if(e.t==="return")go(e.a,e.b,blue)})}
  /* names */
  cx.font="600 12.5px "+V("--sans");cx.lineJoin="round";const zh=document.documentElement.dataset.lang==="zh";
  const tag=(i,t,c)=>{const tw=cx.measureText(t).width,x=Math.max(tw/2+3,Math.min(w-tw/2-3,X(i))),y=Y(i)+(Y(i)>h/2-1&&Y(i)<h-30?22:-13);cx.textAlign="center";cx.strokeStyle=bg;cx.lineWidth=5;cx.strokeText(t,x,y);cx.fillStyle=c;cx.fillText(t,x,y)};
  tag(T.holder,zh?"工具持有者":"tool owner",blue);tag(T.entry,zh?"起点":"start",ink);
}

/* ---- words ---- */
const nm=i=>`<b>${W.name[i]}</b>`;
function say(f){
  const e=f.ev[0],d=distances(W,T.holder)[T.entry];
  if(f.t==="start")return both(`${nm(T.entry)} needs a ${FIELD_EN[T.f]} tool. Its owner, ${nm(T.holder)}, is ${d} ${d>1?"hops":"hop"} away.`,`${nm(T.entry)} 需要一个${FIELD_ZH[T.f]}工具，持有者 ${nm(T.holder)} 与其相距 ${d} 跳。`);
  if(f.r)return both(`Round ${f.r}: ${f.ev.length} ${f.ev.length>1?"requests go":"request goes"} out.`,`第 ${f.r} 轮：发出 ${f.ev.length} 个请求。`);
  const L=e&&e.b>=0?W.label[e.b]:0;
  if(f.t==="ask")return e.note?both(`${nm(e.a)} knows a route through ${nm(e.b)} and asks it.`,`${nm(e.a)} 知道经由 ${nm(e.b)} 的路线，于是向其询问。`)
    :both(`${nm(e.a)} asks ${nm(e.b)}, whose field is ${FIELD_EN[L]}.`,`${nm(e.a)} 询问 ${nm(e.b)}，其领域为${FIELD_ZH[L]}。`);
  if(f.t==="decline")return e.b<0?both(`${nm(e.a)} asks no one.`,`${nm(e.a)} 没有询问任何邻居。`):both(`${nm(e.a)} does not pass the request on. ${nm(e.b)} gets no result.`,`${nm(e.a)} 没有继续转发，${nm(e.b)} 未得到结果。`);
  if(f.t==="stop")return e.b<0?both(`${nm(e.a)} stops asking.`,`${nm(e.a)} 不再询问。`):both(`${nm(e.a)} stops asking. ${nm(e.b)} gets no result.`,`${nm(e.a)} 不再询问，${nm(e.b)} 未得到结果。`);
  if(f.t==="found")return both(`${nm(e.a)} owns the tool and runs it.`,`${nm(e.a)} 持有该工具并运行。`);
  if(f.t==="return")return both(`${nm(e.a)} hands the result back to ${nm(e.b)}.`,`${nm(e.a)} 将结果交回 ${nm(e.b)}。`);
  if(f.t==="limit")return both("All 50 messages are used.","50 条消息已全部用完。");
  const m=f.m,M=m+(m===1?" message":" messages");
  return f.ok?both(`<b>Solved</b> with ${M}.`,`<b>任务成功</b>，共用 ${m} 条消息。`)
    :f.why==="limit"?both("<b>Failed.</b> The message limit was reached before the tool was found.","<b>任务失败。</b>消息用完时仍未找到工具。")
    :both(m?`<b>Failed.</b> The agents gave up after ${M}.`:"<b>Failed.</b> No request was sent.",m?`<b>任务失败。</b>发出 ${m} 条消息后，智能体放弃了。`:"<b>任务失败。</b>没有发出任何请求。");
}
let told=-1;
function words(force){
  const k=Math.min(F.length-1,Math.floor(at));if(k===told&&!force)return;told=k;const f=F[k];
  $("say").innerHTML=say(f);$("say").className=f.t==="end"?(f.ok?"ok":"no"):"";$("msgs").textContent=f.m;$("meter").style.width=f.m*2+"%";$("scrub").value=k;
}
/* ---- player ---- */
function tick(t){
  if(!playing)return;const dt=last?Math.min(100,t-last):0;last=t;const k=Math.floor(at);
  at+=dt*speed/F[Math.min(k,F.length-1)].ms;if(at>=F.length-1){at=F.length-1;setPlay(false)}
  words();paint();if(playing)raf=requestAnimationFrame(tick);
}
function setPlay(on){playing=on;cancelAnimationFrame(raf);last=0;$("play").dataset.on=on?1:0;$("say").setAttribute("aria-live",on?"off":"polite");words(true);if(on)raf=requestAnimationFrame(tick)}
function go(k){setPlay(false);at=Math.max(0,Math.min(F.length-1,k));words(true);paint()}
const rate=()=>$("rate").textContent=RATE[design][size].toFixed(1)+"%";
/* ---- settings ---- */
$("designs").innerHTML=DESIGNS.map(d=>`<label><input type="radio" name="d" value="${d.id}"${d.id===design?" checked":""}><span class="dn">${d.name}</span><span class="dv"></span><span class="db"><i></i><u></u></span></label>`).join("");
function settings(){
  $("o").textContent=SIZES[size].toLocaleString("en");$("s").setAttribute("aria-valuetext",SIZES[size]);
  [...$("designs").children].forEach((l,i)=>{const d=DESIGNS[i],v=d.real[size],p=d.pred[size-3];l.querySelector(".dv").textContent=v.toFixed(1)+"%";l.querySelector("i").style.width=v+"%";const u=l.querySelector("u");u.hidden=p===undefined;if(p!==undefined)u.style.left=p+"%"});
  const d=DESIGNS.find(d=>d.id===design);$("about").innerHTML=both(d.en,d.zh);$("tickkey").style.visibility=size>2?"visible":"hidden";
}
$("designs").addEventListener("change",e=>{design=e.target.value;settings();restart(true)});
$("s").addEventListener("input",()=>{size=+$("s").value;task=plain;settings();newWorld();newTask();restart(true)});
$("new").addEventListener("click",()=>{task=plain=(plain+1)%40;newTask();restart(true)});
$("win").addEventListener("click",()=>{const n=SEEDS[size].length;for(let k=1;k<=n;k++)if(solves((task+k)%n)){task=(task+k)%n;break}newTask();restart(true)});
$("play").addEventListener("click",()=>{if(playing)return go(Math.floor(at));if(at>=F.length-1)at=0;setPlay(true)});
$("back").addEventListener("click",()=>go(Math.ceil(at)-1));$("next").addEventListener("click",()=>go(Math.floor(at)+1));
$("scrub").addEventListener("input",()=>go(+$("scrub").value));
const SPEEDS=[.25,.5,.75,1,1.5,2,3,4,6];
$("speed").addEventListener("input",()=>{speed=SPEEDS[+$("speed").value];$("x").textContent=speed+"×";$("speed").setAttribute("aria-valuetext",speed+"×")});
new ResizeObserver(paint).observe(cv);addEventListener("theme",paint);$("lang").addEventListener("click",()=>setTimeout(paint));
settings();newWorld();newTask();restart(true);
