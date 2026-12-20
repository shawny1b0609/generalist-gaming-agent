"use strict";
const el = id => document.getElementById(id);
const put = (id, val) => { el(id).textContent = val; };
const show = (id, flag) => { el(id).hidden = !flag; };
const selected = (id, flag) => el(id).setAttribute("aria-pressed", String(flag));
const fmt = n => n.toLocaleString("en-US", {maximumFractionDigits:3});
const date = v => new Date(Date.parse(v.at) + 28800000).toISOString().slice(0,16).replace("T"," ");
const clock = t => String(Math.floor(t/60)).padStart(2,"0")+":"+String(Math.floor(t%60)).padStart(2,"0");
const video = el("film");
const repo = "https://github.com/shawny1b0609/generalist-gaming-agent/blob/main/";
const state = {games:[],active:null,tape:null,clip:false,ticket:0};
const fetchData = async path => {
  const res = await fetch(path);
  if (!res.ok) throw Error("Cannot load "+path);
  return res.json();
};
function problem(err) {
  put("problem",err.message+". See the data files on GitHub.");
  show("problem",true);
}
function thumb(game) {
  return game.kind !== "control" ? "play/"+game.id+"/"+game.screens[5].frame+".jpg" : "play/"+game.id+".jpg";
}
function renderTable(mode) {
  const {trials,snapshots} = state.history;
  let best = -Infinity;
  const leaders = trials.filter(row => {
    if (row.status !== "COMPLETE" || row.score === null || row.score <= best) return false;
    best = row.score;
    return true;
  });
  const heads = {leaders:["Agent","Score","Change","First observed rank"],
    runs:["Submitted","Run","Score","Change","Submission ID"],ranks:["Observed","Score","Rank","Teams"]};
  for (const id of Object.keys(heads)) selected(id,id===mode);
  const rows = mode==="ranks" ? snapshots : mode==="leaders" ? leaders : trials;
  const table = el("results");
  table.replaceChildren();
  const tr = table.createTHead().insertRow();
  for (const s of heads[mode]) {
    const th = document.createElement("th");
    th.textContent=s; th.scope="col"; tr.append(th);
  }
  const tbody=table.createTBody();
  for (const r of [...rows].reverse()) {
    const score = r.score == null ? (r.status==="ERROR"?"Error":r.status==="COMPLETE"?"No score":"Pending") : r.score.toFixed(3);
    const seen = snapshots.find(x => Date.parse(x.at)>=Date.parse(r.at) && x.score===r.score);
    const values = mode==="ranks" ? [date(r),score,fmt(r.place),fmt(r.teams)] :
      mode==="leaders" ? [r.name,score,r.change,seen?fmt(seen.place)+" / "+fmt(seen.teams):"—"] :
      [date(r),r.name,score,r.change,r.id];
    const row=tbody.insertRow();
    values.forEach((text,i) => {
      const cell=row.insertCell(); cell.textContent=text;
      if (heads[mode][i]==="Change") cell.className="change";
      if (heads[mode][i]==="Score") cell.className="metric";
    });
  }
  put("table-note", "Times are UTC+8. Ranks belong to the team at the time of a snapshot. Each submission has its own score.");
}
function normalize(s) {
  return s.replaceAll("Arrow", "").replaceAll("mouse.left","LMB").replaceAll("mouse.right","RMB")
          .replaceAll("+( ", " (").replaceAll("+(", " (");
}
function readout(t, at, text, value) {
  put("clock",clock(t));
  put("ago",at!=null?"· "+clock(at/20):"");
  put("action",text?normalize(text):"—");
  put("early",value==null?"—":fmt(value));
}
function frame() {
  const g=state.active;
  if (!g || state.clip) return;
  const n=Number(el("seek").value);
  const s=g.screens[n];
  el("still").src="play/"+g.id+"/"+s.frame+".jpg";
  el("still").alt=g.name+" at "+clock(s.frame/20);
  el("prev").disabled=n===0;
  el("next").disabled=n===g.screens.length-1;
  const minute=Math.floor(s.frame/1200);
  readout(s.frame/20,s.action?.[0],s.action?.[1],g.minutes[minute-1]);
}
function tick() {
  const info=state.tape;
  if (!state.clip || !info) return;
  const t=video.currentTime;
  const f=Math.floor(t*info.fps+1e-4);
  const last = info.actions.findLast(x=>x[0]<=f);
  const score=info.score.findLast(x=>x[0]<=f);
  const moves = last?.[1].map(x => x[0]) || [];
  const s=moves.length ? moves[0] + (moves[0]!==moves.at(-1) ? " → "+moves.at(-1) : "") : "";
  readout(t,last?.[0],s,score?.[1]);
}
async function view(clip) {
  const g=state.active;
  const ticket=++state.ticket;
  state.clip=clip; state.tape=null;
  video.pause(); video.removeAttribute("src"); video.load();
  show("film",clip); show("still",!clip); show("advance",!clip);
  show("tabs",Boolean(g.video && g.screens));
  selected("clip",clip); selected("stills",!clip);
  put("earlylabel",clip?"Best so far":"Last full min");
  put("story",g.note);
  const recorded = g.kind === "local";
  put("status",clip?(recorded?
    "Direct local recording with a 27B model. The Kaggle submission uses 125B.":g.kind==="agent"?
    "First two minutes reconstructed from logged inputs. Check the original observations for the entire run.":
    "Direct recording of Kite’s fast controller. The vision-language model was disabled."):
    "Original screen observations, roughly 30 seconds apart. Best value at the last completed minute.");
  el("evidence").href=repo+(clip?"docs/play/"+g.video+".json":"docs/data/games.json");
  readout(0,null,null,null);
  if (!clip) {
    frame();
    return;
  }
  video.poster="play/"+g.video+".jpg";
  video.src="play/"+g.video+".mp4";
  const info = await fetchData("play/"+g.video+".json");
  if (ticket!==state.ticket) return;
  state.tape=info; tick();
}
function activate(g) {
  state.active=g;
  el("choose").value=g.id;
  for (const btn of el("library").children) btn.setAttribute("aria-pressed",String(btn.dataset.key===g.id));
  el("seek").max=(g.screens?.length || 1)-1;
  el("seek").value=0;
  put("genre",(g.kind==="local"?"Shelter · Local 27B":g.kind==="agent"?"Kite · 125B":"Kite · Controls only")+"  /  "+g.genre); put("title",g.name);
  put("bestlabel",g.kind==="control"?"2 min best":"10 min best");
  put("peak",fmt(g.peak)+" "+g.unit);
  put("seed","Seed "+g.seed);
  el("original").href=g.source.repo;
  history.replaceState(null,"","#play-"+g.id);
  view(Boolean(g.video)).catch(problem);
}
function library(mode, first) {
  const group=state.games.filter(g=>g.kind===mode);
  for (const id of ["local","agent","control"]) selected(id,mode===id);
  const box=el("library"); box.replaceChildren();
  el("choose").replaceChildren();
  el("choose").onchange=()=>activate(group.find(g=>g.id===el("choose").value));
  for (const g of group) {
    el("choose").add(new Option(g.name+" · "+g.genre,g.id));
    const btn=document.createElement("button");
    const img=document.createElement("img");img.src=thumb(g);img.alt="";
    const title=document.createElement("b");title.textContent=g.name;
    const label=document.createElement("small");label.textContent=g.genre+(g.video?"  ·  Play":"  ·  Stills");
    const details=document.createElement("span");details.append(title,label);
    btn.type="button";btn.dataset.key=g.id;btn.append(img,details);
    btn.onclick=()=>activate(g);
    box.append(btn);
  }
  const active=first || group[0];
  const pos=scrollY,hash=location.hash;
  activate(active);
  if (!first && ["#record","#method","#watch"].includes(hash) && !pos) {
    history.replaceState(null,"",hash);requestAnimationFrame(()=>el(hash.slice(1)).scrollIntoView());
  }
}
async function boot() {
  const [hist,games]=await Promise.all([fetchData("data/results.json"),fetchData("data/games.json")]);
  state.history=hist;state.games=games;
  const last=hist.snapshots.at(-1);
  put("score",Math.max(...hist.trials.filter(t=>t.status==="COMPLETE" && t.score!=null).map(t=>t.score)).toFixed(3));
  put("rank","#"+fmt(last.place));const denom=document.createElement("em");denom.textContent=" / "+fmt(last.teams);el("rank").append(denom);
  put("asof","Kaggle snapshot  ·  "+date(last)+" UTC+8");
  put("counts",new Set(games.map(g=>g.game)).size+" games  ·  "+games.length+" sessions");
  const start=games.find(g=>location.hash==="#play-"+g.id);
  library(start?.kind || "local",start);
  renderTable("leaders");
  for (const id of ["local","agent","control"]) el(id).onclick=()=>library(id);
  for (const id of ["leaders","runs","ranks"]) el(id).onclick=()=>renderTable(id);
  for (const id of ["clip","stills"]) el(id).onclick=()=>view(id==="clip").catch(problem);
  el("prev").onclick=()=>{el("seek").stepDown();frame();};
  el("next").onclick=()=>{el("seek").stepUp();frame();};
  el("seek").oninput=frame;
  for (const ev of ["timeupdate","seeking","ended","pause"])video.addEventListener(ev,tick);
}
boot().catch(problem);
