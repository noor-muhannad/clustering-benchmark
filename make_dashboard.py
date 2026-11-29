"""
Build results/dashboard.html (one self-contained file, opens offline) from
results/results.csv + results/catalog.json.

    python make_dashboard.py
"""
import json

import numpy as np
import pandas as pd

import config
from metrics import LOWER_IS_BETTER

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Clustering Benchmark — ClustBench</title>
<style>
.viz-root{color-scheme:light;
  --surface-0:#f6f6f4;--surface-1:#ffffff;--border:#e3e3df;--grid:#ececea;
  --text-primary:#191919;--text-secondary:#666666;--text-muted:#8a8a86;
  --series-1:#257de0;--series-1-soft:#cce3fd;--hl:#f47230;
  --good:#0aac23;--warning:#fbb315;--critical:#dc3c3d;--success-text:#006c10;
  --seq-0:#f3f7fc;--seq-1:#cce3fd;--seq-2:#9dc8f7;--seq-3:#6aabf1;--seq-4:#338ced;--seq-5:#2370cd;--seq-6:#1757ac;--seq-7:#0e3d7e;}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
  --surface-0:#111111;--surface-1:#191919;--border:#2e2e2e;--grid:#262626;
  --text-primary:#efefef;--text-secondary:#9c9c9c;--text-muted:#777;
  --series-1:#338ced;--series-1-soft:#1d3555;--hl:#e76624;--success-text:#4fd067;
  --seq-0:#1c2129;--seq-1:#0e3d7e;--seq-2:#1757ac;--seq-3:#2370cd;--seq-4:#338ced;--seq-5:#6aabf1;--seq-6:#9dc8f7;--seq-7:#cce3fd;}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;
  --surface-0:#111111;--surface-1:#191919;--border:#2e2e2e;--grid:#262626;
  --text-primary:#efefef;--text-secondary:#9c9c9c;--text-muted:#777;
  --series-1:#338ced;--series-1-soft:#1d3555;--hl:#e76624;--success-text:#4fd067;
  --seq-0:#1c2129;--seq-1:#0e3d7e;--seq-2:#1757ac;--seq-3:#2370cd;--seq-4:#338ced;--seq-5:#6aabf1;--seq-6:#9dc8f7;--seq-7:#cce3fd;}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
.viz-root{background:var(--surface-0);color:var(--text-primary);min-height:100vh;padding:28px 32px 60px}
.wrap{max-width:1240px;margin:0 auto}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;margin-bottom:18px}
h1{font-size:24px;margin:0 0 4px;letter-spacing:-.01em}
.sub{color:var(--text-secondary);font-size:13px}
.filters{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:14px 0 20px;padding:10px 12px;background:var(--surface-1);border:1px solid var(--border);border-radius:10px}
.filters label{font-size:12px;color:var(--text-secondary);display:flex;gap:6px;align-items:center}
select,button.tg{font:inherit;font-size:13px;padding:5px 8px;border-radius:6px;border:1px solid var(--border);background:var(--surface-1);color:var(--text-primary)}
button.tg{cursor:pointer}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:20px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.tile .v{font-size:28px;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.tile .l{font-size:12px;color:var(--text-secondary)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:980px){.grid2{grid-template-columns:1fr}}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:18px 18px 14px;margin-bottom:16px;min-width:0}
.card h2{font-size:15px;margin:0 0 2px}
.card .note{font-size:12px;color:var(--text-secondary);margin-bottom:12px}
.card .head{display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap}
svg text{fill:var(--text-secondary);font-size:11px}
svg .lbl{fill:var(--text-primary);font-size:11.5px}
svg .val{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
.bar{fill:var(--series-1)}
.bar.dim{fill:var(--series-1-soft)}
.bar:hover,.dot:hover{fill:var(--hl)}
.gridline{stroke:var(--grid)}
.axis{stroke:var(--border)}
.dot{fill:var(--series-1);stroke:var(--surface-1);stroke-width:2}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);box-shadow:0 4px 18px rgba(0,0,0,.14);border-radius:8px;padding:8px 10px;font-size:12px;max-width:320px;display:none;z-index:9}
#tip b{font-weight:600}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:left;white-space:nowrap}
th{color:var(--text-secondary);font-weight:600;cursor:pointer;position:sticky;top:0;background:var(--surface-1)}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.scroll{max-height:520px;overflow:auto}
.pill{display:inline-flex;align-items:center;gap:4px;font-size:11.5px;padding:1px 7px;border-radius:99px;border:1px solid var(--border)}
.reason{white-space:normal;color:var(--text-secondary)}
.legend{display:flex;gap:6px;align-items:center;font-size:11px;color:var(--text-secondary)}
.legend .sw{width:16px;height:10px;border-radius:2px}
.empty{color:var(--text-muted);font-size:13px;padding:20px 0}
</style>
</head>
<body>
<div class="viz-root"><div class="wrap">
<header>
  <div>
    <h1>Clustering Algorithms Benchmark</h1>
    <div class="sub">ClustBench datasets (Gagolewski, SoftwareX 2022) · teacher's list, part 1 · generated __DATE__</div>
  </div>
  <button class="tg" id="theme">Toggle theme</button>
</header>

<div class="filters">
  <label>Battery <select id="fBattery"></select></label>
  <label>Family <select id="fFamily"></select></label>
  <label title="How a failed run (timeout / error) counts in the ranking">Failed runs
    <select id="fFail"><option value="skip">excluded from mean</option><option value="zero">count as ARI = 0</option></select></label>
</div>

<div class="tiles" id="tiles"></div>

<div class="card">
  <div class="head"><div><h2>Overall ranking — mean ARI (common score)</h2>
  <div class="note">ARI vs. ClustBench reference partitions: reference noise ignored, best over references (ClustBench methodology). Bar label = mean · coverage = datasets completed.</div></div></div>
  <div id="rank"></div>
</div>

<div class="card">
  <div class="head"><div><h2>Teacher's metrics — ranking per metric</h2>
  <div class="note" id="metricNote"></div></div>
  <label class="sub">Metric <select id="fMetric"></select></label></div>
  <div id="metricRank"></div>
</div>

<div class="grid2">
  <div class="card"><h2>Families — mean ARI</h2><div class="note">Average over all runs of the family's algorithms.</div><div id="fam"></div></div>
  <div class="card"><h2>Speed vs. quality</h2><div class="note">Median runtime (log scale) vs. mean ARI, one dot per algorithm.</div><div id="scatter"></div></div>
</div>

<div class="card">
  <div class="head"><div><h2>Mean ARI per battery</h2><div class="note">Darker = higher ARI. Empty cell = no completed run.</div></div>
  <div class="legend" id="heatLegend"></div></div>
  <div class="scroll" id="heat"></div>
</div>

<div class="card">
  <h2>Summary table</h2><div class="note">Means over completed runs. Click a column to sort. Arrow = direction (↑ higher is better, ↓ lower is better).</div>
  <div class="scroll" id="table"></div>
</div>

<div class="grid2">
  <div class="card"><h2>Run status</h2><div class="note">Completed / timeout / error per algorithm.</div><div class="scroll" id="status"></div></div>
  <div class="card"><h2>Not run</h2><div class="note" id="notrunNote"></div><div class="scroll" id="notrun"></div></div>
</div>
</div>
<div id="tip"></div>
</div>

<script>
const ROWS = __ROWS__;
const CAT = __CATALOG__;
const LOWER = new Set(__LOWER__);
const $ = s => document.querySelector(s);
const tip = $('#tip');
const fmt = (v, d=3) => (v==null || !isFinite(v)) ? '—' : (Math.abs(v) >= 1000 ? v.toExponential(2) : v.toFixed(d));
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const mean = a => { const b=a.filter(v=>v!=null&&isFinite(v)); return b.length? b.reduce((x,y)=>x+y,0)/b.length : null; };
const median = a => { const b=a.filter(v=>v!=null&&isFinite(v)).sort((x,y)=>x-y); if(!b.length) return null; const m=b.length>>1; return b.length%2?b[m]:(b[m-1]+b[m])/2; };
function showTip(e, html){ tip.innerHTML=html; tip.style.display='block'; const r=tip.getBoundingClientRect();
  let x=e.clientX+14, y=e.clientY+14; if(x+r.width>innerWidth-8) x=e.clientX-r.width-14; if(y+r.height>innerHeight-8) y=e.clientY-r.height-14;
  tip.style.left=x+'px'; tip.style.top=y+'px'; }
const hideTip = () => tip.style.display='none';

// theme toggle
$('#theme').onclick = () => { const d = document.documentElement;
  const dark = d.dataset.theme ? d.dataset.theme==='dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  d.dataset.theme = dark ? 'light' : 'dark'; };

const runnable = CAT.algorithms.filter(a=>a.runnable);
const metricsOf = Object.fromEntries(CAT.algorithms.map(a=>[a.name,a.metrics]));
const familyOf = Object.fromEntries(CAT.algorithms.map(a=>[a.name,a.family]));
const batteries = [...new Set(ROWS.map(r=>r.battery))].sort();
const families = [...new Set(runnable.map(a=>a.family))].sort();
$('#fBattery').innerHTML = '<option value="">All</option>' + batteries.map(b=>`<option>${esc(b)}</option>`).join('');
$('#fFamily').innerHTML = '<option value="">All</option>' + families.map(b=>`<option>${esc(b)}</option>`).join('');
const allMetrics = [...new Set(runnable.flatMap(a=>a.metrics))];
$('#fMetric').innerHTML = allMetrics.map(m=>`<option>${esc(m)}</option>`).join('');

function filtered(){ const b=$('#fBattery').value, f=$('#fFamily').value;
  return ROWS.filter(r=>(!b||r.battery===b)&&(!f||r.family===f)); }

function agg(rows){
  const failZero = $('#fFail').value==='zero';
  const by = {};
  for(const r of rows){ (by[r.algorithm] ||= []).push(r); }
  return Object.entries(by).map(([name, rs])=>{
    const ok = rs.filter(r=>r.status==='ok');
    const ariVals = rs.map(r=> r.status==='ok' ? r.ARI_common : (failZero ? 0 : null));
    const o = {name, family: familyOf[name], runs: rs.length, ok: ok.length,
      timeout: rs.filter(r=>r.status==='timeout').length,
      error: rs.filter(r=>!['ok','timeout'].includes(r.status)).length,
      ari: mean(ariVals), runtime: median(ok.map(r=>r.Runtime)), memory: median(ok.map(r=>r.Memory))};
    for(const m of metricsOf[name]||[]) o['m:'+m] = (m==='Runtime')? mean(ok.map(r=>r.Runtime)) : (m==='Memory'? mean(ok.map(r=>r.Memory)) : mean(ok.map(r=>r[m])));
    return o; });
}

// ---------- horizontal bar chart
function hbar(el, items, {valueKey, lower=false, sub=null, tipFn}){
  items = items.filter(d=>d[valueKey]!=null && isFinite(d[valueKey]));
  if(!items.length){ el.innerHTML='<div class="empty">No data for this selection.</div>'; return; }
  items.sort((a,b)=> lower ? a[valueKey]-b[valueKey] : b[valueKey]-a[valueKey]);
  const W = el.clientWidth || 900, rowH = 22, padL = 250, padR = 110, top = 18;
  const H = top + items.length*rowH + 6;
  const vals = items.map(d=>d[valueKey]); let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  if(hi===lo) hi = lo+1;
  const x = v => padL + (v-lo)/(hi-lo)*(W-padL-padR);
  let s = `<svg width="${W}" height="${H}" role="img">`;
  const ticks = 5; for(let i=0;i<=ticks;i++){ const v=lo+(hi-lo)*i/ticks; const xx=x(v);
    s+=`<line class="gridline" x1="${xx}" x2="${xx}" y1="${top-4}" y2="${H-4}"/><text x="${xx}" y="${top-7}" text-anchor="middle">${fmt(v,2)}</text>`; }
  s += `<line class="axis" x1="${x(0)}" x2="${x(0)}" y1="${top-4}" y2="${H-4}"/>`;
  items.forEach((d,i)=>{ const y = top + i*rowH; const v=d[valueKey]; const x0=x(Math.min(0,v)), x1=x(Math.max(0,v));
    const w = Math.max(1.5, x1-x0);
    s += `<g data-i="${i}" class="hit"><rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/>
      <text class="lbl" x="${padL-10}" y="${y+rowH/2+4}" text-anchor="end">${esc(d.name)}</text>
      <rect class="bar" x="${x0}" y="${y+5}" width="${w}" height="${rowH-10}" rx="3"/>
      <text class="val" x="${x1+6}" y="${y+rowH/2+4}">${fmt(v)}${sub? '  · '+sub(d):''}</text></g>`; });
  s += '</svg>'; el.innerHTML = s;
  el.querySelectorAll('g.hit').forEach(g=>{ const d=items[+g.dataset.i];
    g.onmousemove = e=>showTip(e, tipFn(d)); g.onmouseleave = hideTip; });
}

function render(){
  const rows = filtered(); const A = agg(rows);
  const nAlg = CAT.algorithms.length, nRun = runnable.length;
  const okRuns = rows.filter(r=>r.status==='ok').length;
  const datasets = new Set(rows.map(r=>r.battery+'/'+r.dataset)).size;
  const best = A.filter(a=>a.ari!=null).sort((a,b)=>b.ari-a.ari)[0];
  $('#tiles').innerHTML = [
    [nAlg, 'algorithms in the list (after removing ' + Object.keys(CAT.duplicates_removed).length + ' duplicates)'],
    [nRun, 'run (library implementation)'], [nAlg-nRun, 'not run'],
    [datasets, 'datasets'], [okRuns + ' / ' + rows.length, 'runs completed'],
    [best? best.name : '—', 'best mean ARI' + (best? ' (' + fmt(best.ari) + ')':'')]
  ].map(([v,l])=>`<div class="tile"><div class="v" style="${String(v).length>10?'font-size:17px;padding-top:9px;padding-bottom:5px':''}">${esc(v)}</div><div class="l">${esc(l)}</div></div>`).join('');

  hbar($('#rank'), A.map(a=>({...a})), {valueKey:'ari', sub:d=>`${d.ok}/${d.runs}`,
    tipFn:d=>`<b>${esc(d.name)}</b><br>${esc(d.family)}<br>mean ARI: <b>${fmt(d.ari)}</b><br>completed: ${d.ok}/${d.runs} (timeout ${d.timeout}, error ${d.error})<br>median runtime: ${fmt(d.runtime,3)} s`});

  // per-metric
  const m = $('#fMetric').value; const lower = LOWER.has(m);
  const withM = A.filter(a=>(metricsOf[a.name]||[]).includes(m)).map(a=>({...a, mv:a['m:'+m]}));
  $('#metricNote').textContent = `${withM.length} algorithms list “${m}” in the teacher's file · ${lower?'lower is better ↓':'higher is better ↑'}` + (m==='Memory'?' · peak MB':'') + (m==='Runtime'?' · seconds':'');
  hbar($('#metricRank'), withM, {valueKey:'mv', lower, sub:d=>`${d.ok}/${d.runs}`,
    tipFn:d=>`<b>${esc(d.name)}</b><br>${esc(m)}: <b>${fmt(d.mv,4)}</b><br>completed: ${d.ok}/${d.runs}`});

  // families
  const famRows = {}; for(const r of rows){ if(r.status==='ok') (famRows[r.family] ||= []).push(r.ARI_common); }
  const fam = Object.entries(famRows).map(([name,v])=>({name, ari:mean(v), n:v.length,
    algs:[...new Set(rows.filter(r=>r.family===name).map(r=>r.algorithm))].length}));
  hbar($('#fam'), fam, {valueKey:'ari', sub:d=>d.algs+' alg.', tipFn:d=>`<b>${esc(d.name)}</b><br>mean ARI: ${fmt(d.ari)}<br>${d.algs} algorithms · ${d.n} runs`});

  scatter($('#scatter'), A.filter(a=>a.ari!=null&&a.runtime>0));
  heat(rows); table(A); status(A); notrun();
}

function scatter(el, items){
  if(!items.length){ el.innerHTML='<div class="empty">No data.</div>'; return; }
  const W = el.clientWidth||560, H = 360, pl=46, pr=16, pt=12, pb=38;
  const lx = items.map(d=>Math.log10(d.runtime)); let x0=Math.floor(Math.min(...lx)), x1=Math.ceil(Math.max(...lx)); if(x1===x0) x1++;
  let y0=Math.min(0,...items.map(d=>d.ari)), y1=Math.max(1e-9,...items.map(d=>d.ari)); y1=Math.ceil(y1*10)/10; y0=Math.floor(y0*10)/10;
  const X=v=>pl+(Math.log10(v)-x0)/(x1-x0)*(W-pl-pr), Y=v=>pt+(1-(v-y0)/(y1-y0))*(H-pt-pb);
  let s=`<svg width="${W}" height="${H}">`;
  for(let e=x0;e<=x1;e++){ const xx=pl+(e-x0)/(x1-x0)*(W-pl-pr); s+=`<line class="gridline" x1="${xx}" x2="${xx}" y1="${pt}" y2="${H-pb}"/><text x="${xx}" y="${H-pb+16}" text-anchor="middle">${e>=0?Math.pow(10,e):Math.pow(10,e).toFixed(-e)} s</text>`; }
  for(let i=0;i<=5;i++){ const v=y0+(y1-y0)*i/5, yy=Y(v); s+=`<line class="gridline" x1="${pl}" x2="${W-pr}" y1="${yy}" y2="${yy}"/><text x="${pl-6}" y="${yy+4}" text-anchor="end">${v.toFixed(1)}</text>`; }
  s+=`<text x="${(W+pl)/2}" y="${H-4}" text-anchor="middle">median runtime per dataset</text>`;
  const top = [...items].sort((a,b)=>b.ari-a.ari).slice(0,3).map(d=>d.name);
  const placed = [];
  items.forEach((d,i)=>{ s+=`<circle class="dot" data-i="${i}" cx="${X(d.runtime)}" cy="${Y(d.ari)}" r="5"/>`; });
  [...items].sort((a,b)=>b.ari-a.ari).slice(0,3).forEach(d=>{ const lx=X(d.runtime)+8, ly=Y(d.ari)-7, w=d.name.length*6.2;
    if(lx+w > W-pr || placed.some(p=>Math.abs(p.y-ly)<14 && lx<p.x+p.w && p.x<lx+w)) return;
    placed.push({x:lx,y:ly,w}); s+=`<text class="lbl" x="${lx}" y="${ly}">${esc(d.name)}</text>`; });
  s+='</svg>'; el.innerHTML=s;
  el.querySelectorAll('circle').forEach(c=>{ const d=items[+c.dataset.i];
    c.onmousemove=e=>showTip(e,`<b>${esc(d.name)}</b><br>mean ARI: ${fmt(d.ari)}<br>median runtime: ${fmt(d.runtime,4)} s`); c.onmouseleave=hideTip; });
}

function heat(rows){
  const bats = [...new Set(rows.map(r=>r.battery))].sort();
  const algs = [...new Set(rows.map(r=>r.algorithm))];
  const cell = {}; for(const r of rows) if(r.status==='ok') ((cell[r.algorithm] ||= {})[r.battery] ||= []).push(r.ARI_common);
  const overall = a => mean(Object.values(cell[a]||{}).flat());
  algs.sort((a,b)=>(overall(b)??-9)-(overall(a)??-9));
  const steps = ['--seq-1','--seq-2','--seq-3','--seq-4','--seq-5','--seq-6','--seq-7'];
  const col = v => v==null ? 'transparent' : `var(${steps[Math.max(0,Math.min(6,Math.floor(Math.max(0,v)*7)))]})`;
  $('#heatLegend').innerHTML = 'ARI ' + steps.map((s,i)=>`<span class="sw" style="background:var(${s})" title="${(i/7).toFixed(2)}–${((i+1)/7).toFixed(2)}"></span>`).join('') + ' 0 → 1';
  let h = '<table><thead><tr><th>Algorithm</th>' + bats.map(b=>`<th style="text-align:center">${esc(b)}</th>`).join('') + '</tr></thead><tbody>';
  for(const a of algs){ h += `<tr><td>${esc(a)}</td>`; for(const b of bats){ const v = mean((cell[a]||{})[b]||[]);
    h += `<td class="num" style="background:${col(v)};color:${v!=null&&v>0.57?'#fff':'var(--text-primary)'};text-align:center;border:2px solid var(--surface-1)" title="${esc(a)} · ${esc(b)}: ${fmt(v)}">${fmt(v,2)}</td>`; }
    h += '</tr>'; }
  $('#heat').innerHTML = h + '</tbody></table>';
}

let sortKey='ari', sortDir=-1;
function table(A){
  const cols = [['name','Algorithm'],['family','Family'],['ari','ARI (common) ↑'],['ok','Done'],['runtime','Runtime s ↓'],['memory','Peak MB ↓']];
  const metricCols = allMetrics.filter(m=>!['Runtime','Memory','ARI'].includes(m));
  const all = cols.concat(metricCols.map(m=>['m:'+m, m + (LOWER.has(m)?' ↓':' ↑')]));
  const rows = [...A].sort((a,b)=>{ const x=a[sortKey], y=b[sortKey];
    if(x==null) return 1; if(y==null) return -1; return (typeof x==='string'? x.localeCompare(y) : x-y)*sortDir; });
  let h = '<table><thead><tr>' + all.map(([k,l])=>`<th data-k="${k}">${esc(l)}${sortKey===k?(sortDir<0?' ▾':' ▴'):''}</th>`).join('') + '</tr></thead><tbody>';
  for(const r of rows){ h += '<tr>' + all.map(([k])=>{ const v=r[k];
    if(k==='name'||k==='family') return `<td>${esc(v)}</td>`;
    if(k==='ok') return `<td class="num">${r.ok}/${r.runs}</td>`;
    return `<td class="num">${fmt(v, k==='runtime'?3:3)}</td>`; }).join('') + '</tr>'; }
  $('#table').innerHTML = h + '</tbody></table>';
  $('#table').querySelectorAll('th').forEach(th=>th.onclick=()=>{ const k=th.dataset.k; if(sortKey===k) sortDir*=-1; else {sortKey=k; sortDir=(k==='name'||k==='family')?1:-1;} table(A); });
}

function status(A){
  const rows=[...A].sort((a,b)=>(b.timeout+b.error)-(a.timeout+a.error)||a.name.localeCompare(b.name));
  let h='<table><thead><tr><th>Algorithm</th><th>Done</th><th>Timeout</th><th>Error</th></tr></thead><tbody>';
  for(const r of rows) h+=`<tr><td>${esc(r.name)}</td><td class="num">✓ ${r.ok}</td><td class="num">${r.timeout?'⏱ '+r.timeout:'—'}</td><td class="num">${r.error?'✕ '+r.error:'—'}</td></tr>`;
  $('#status').innerHTML=h+'</tbody></table>';
}

function notrun(){
  const nr = CAT.algorithms.filter(a=>!a.runnable);
  $('#notrunNote').textContent = `${nr.length} algorithms have no ready library implementation or do not apply to tabular data. Duplicates removed: ` +
    Object.entries(CAT.duplicates_removed).map(([a,b])=>`${a} → ${b}`).join('; ') + '.';
  let h='<table><thead><tr><th>Algorithm</th><th>Family</th><th>Reason</th></tr></thead><tbody>';
  for(const a of nr) h+=`<tr><td>${esc(a.name)}</td><td>${esc(a.family)}</td><td class="reason">${esc(a.reason)}</td></tr>`;
  $('#notrun').innerHTML=h+'</tbody></table>';
}

['#fBattery','#fFamily','#fFail','#fMetric'].forEach(s=>$(s).onchange=render);
let rt; addEventListener('resize',()=>{clearTimeout(rt); rt=setTimeout(render,150);});
render();
</script>
</body>
</html>
"""


def main():
    df = pd.read_csv(config.RESULTS_CSV)
    cat = json.loads((config.RESULTS_CSV.parent / "catalog.json").read_text())
    df = df.replace([np.inf, -np.inf], np.nan)
    rows = json.loads(df.to_json(orient="records"))
    html = (TEMPLATE
            .replace("__ROWS__", json.dumps(rows))
            .replace("__CATALOG__", json.dumps(cat))
            .replace("__LOWER__", json.dumps(sorted(LOWER_IS_BETTER)))
            .replace("__DATE__", pd.Timestamp.now().strftime("%Y-%m-%d %I:%M %p")))
    config.DASHBOARD_HTML.write_text(html, encoding="utf-8")
    print(f"Dashboard written: {config.DASHBOARD_HTML}")


if __name__ == "__main__":
    main()
