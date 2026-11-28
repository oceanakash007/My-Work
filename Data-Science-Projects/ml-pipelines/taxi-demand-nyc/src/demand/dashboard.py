"""Writes a single self-contained HTML dashboard (no network access needed to open it)."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --surface:#fcfcfb; --plane:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e; --grid:#e4e3df;
          --series:#2a78d6; --band:#cde2fb; --actual:#52514e; --warn-bg:#fdf3d7; --warn-ink:#5c4300; }
  @media (prefers-color-scheme: dark) {
    :root { --surface:#1a1a19; --plane:#0d0d0d; --ink:#f0efec; --ink2:#c3c2b7; --grid:#383835;
            --series:#3987e5; --band:#184f95; --actual:#c3c2b7; --warn-bg:#3d3212; --warn-ink:#f5e2a8; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--plane); color:var(--ink); font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
  main { max-width:1000px; margin:0 auto; padding:20px 16px 40px; }
  h1 { font-size:22px; margin:0 0 4px; text-wrap:balance; }
  h2 { font-size:16px; margin:0 0 10px; }
  .sub { color:var(--ink2); margin:0 0 16px; }
  .warn { background:var(--warn-bg); color:var(--warn-ink); padding:10px 12px; border-radius:8px; margin:0 0 16px; font-weight:600; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:16px; }
  .card { background:var(--surface); border:1px solid var(--grid); border-radius:10px; padding:14px; }
  .kpi .label { color:var(--ink2); font-size:13px; }
  .kpi .value { font-size:26px; font-weight:650; font-variant-numeric:tabular-nums; }
  .kpi .note { color:var(--ink2); font-size:12px; }
  .filters { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
  select { font:inherit; color:var(--ink); background:var(--surface); border:1px solid var(--grid); border-radius:6px; padding:5px 8px; max-width:100%; }
  .legend { display:flex; gap:16px; flex-wrap:wrap; color:var(--ink2); font-size:13px; margin-bottom:6px; }
  .legend i { display:inline-block; width:18px; height:3px; vertical-align:middle; margin-right:6px; border-radius:2px; }
  .legend i.band { height:10px; background:var(--band); }
  .chart { position:relative; }
  svg { width:100%; height:auto; display:block; }
  svg text { fill:var(--ink2); font-size:11px; }
  .tip { position:absolute; pointer-events:none; background:var(--surface); border:1px solid var(--grid); border-radius:8px;
         padding:8px 10px; font-size:12px; box-shadow:0 2px 8px rgba(0,0,0,.15); display:none; white-space:nowrap; font-variant-numeric:tabular-nums; }
  .tip b { display:block; margin-bottom:2px; }
  .scroll { overflow-x:auto; }
  table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
  th, td { text-align:right; padding:7px 10px; border-bottom:1px solid var(--grid); white-space:nowrap; }
  th:first-child, td:first-child { text-align:left; white-space:normal; }
  th { color:var(--ink2); font-weight:600; font-size:13px; }
  tbody tr { cursor:pointer; }
  tbody tr:hover, tbody tr.sel { background:var(--plane); }
  section { margin-bottom:16px; }
</style>
</head>
<body>
<main>
  <h1 id="title"></h1>
  <p class="sub" id="period"></p>
  <div class="warn" id="warn" hidden></div>
  <div class="kpis" id="kpis"></div>
  <section class="card">
    <div class="filters"><label for="zone">Zone</label><select id="zone"></select></div>
    <div class="legend">
      <span><i style="background:var(--actual)"></i>Actual pickups</span>
      <span><i style="background:var(--series)"></i>Day-ahead forecast</span>
      <span><i class="band"></i><span id="bandlabel"></span></span>
    </div>
    <div class="chart"><svg id="chart" role="img" aria-label="Hourly actual and forecast pickups for the selected zone"></svg><div class="tip" id="tip"></div></div>
  </section>
  <section class="card">
    <h2>Accuracy by zone (select a row to chart it)</h2>
    <div class="scroll"><table><thead><tr><th>Zone</th><th>Mean pickups / hour</th><th>Forecast error (WAPE)</th><th id="refhead"></th></tr></thead><tbody id="rows"></tbody></table></div>
  </section>
</main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
const D = JSON.parse(document.getElementById('payload').textContent);
const $ = id => document.getElementById(id);
const fmt = v => v >= 100 ? Math.round(v).toLocaleString() : v.toFixed(1);
const pct = v => (v * 100).toFixed(1) + '%';
$('title').textContent = D.title; $('period').textContent = D.period;
$('bandlabel').textContent = D.band_label; $('refhead').textContent = D.ref_name + ' (WAPE)';
if (D.warning) { $('warn').hidden = false; $('warn').textContent = D.warning; }
for (const k of D.kpis) {
  const el = document.createElement('div'); el.className = 'card kpi';
  for (const [cls, text] of [['label', k.label], ['value', k.value], ['note', k.note]]) {
    const d = document.createElement('div'); d.className = cls; d.textContent = text; el.appendChild(d);
  }
  $('kpis').appendChild(el);
}
const sel = $('zone'), rows = $('rows');
D.zones.forEach((z, i) => {
  const o = document.createElement('option'); o.value = i; o.textContent = z.name; sel.appendChild(o);
  const tr = document.createElement('tr'); tr.dataset.i = i;
  for (const text of [z.name, fmt(z.mean), pct(z.wape), pct(z.wape_ref)]) {
    const td = document.createElement('td'); td.textContent = text; tr.appendChild(td);
  }
  tr.addEventListener('click', () => { sel.value = i; draw(); });
  rows.appendChild(tr);
});
sel.addEventListener('change', draw);

const NS = 'http://www.w3.org/2000/svg', M = {l: 46, r: 12, t: 12, b: 30};
let W = 900, H = 340;
const svg = $('chart'), tip = $('tip');
const node = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const a in attrs) e.setAttribute(a, attrs[a]); return e; };
const times = D.hours.map(h => new Date(h));
let cur = null;

function draw() {
  const z = D.zones[+sel.value]; cur = z;
  [...rows.children].forEach(tr => tr.classList.toggle('sel', tr.dataset.i === sel.value));
  svg.replaceChildren();
  // Size the drawing to the screen so text stays readable on a phone.
  W = Math.max(300, Math.round(svg.parentNode.clientWidth)); H = W < 600 ? 250 : 340;
  svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
  const narrow = W < 600; let dayNo = 0;
  const n = times.length, top = Math.max(...z.hi, ...z.actual, ...z.forecast, 1) * 1.08;
  const x = i => M.l + (W - M.l - M.r) * i / (n - 1), y = v => H - M.b - (H - M.t - M.b) * v / top;
  const step = Math.pow(10, Math.floor(Math.log10(top / 4))), nice = [1, 2, 5, 10].map(m => m * step).find(s => top / s <= 5);
  for (let v = 0; v <= top; v += nice) {
    svg.appendChild(node('line', {x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: 'var(--grid)', 'stroke-width': 1}));
    const t = node('text', {x: M.l - 8, y: y(v) + 4, 'text-anchor': 'end'}); t.textContent = v.toLocaleString(); svg.appendChild(t);
  }
  times.forEach((d, i) => { if (d.getHours() === 0) {
    svg.appendChild(node('line', {x1: x(i), x2: x(i), y1: H - M.b, y2: H - M.b + 4, stroke: 'var(--grid)'}));
    if (narrow && dayNo++ % 2) return;
    const t = node('text', {x: x(i), y: H - 8, 'text-anchor': i === 0 ? 'start' : 'middle'});
    t.textContent = d.toLocaleDateString(undefined, narrow ? {month: 'short', day: 'numeric'} : {weekday: 'short', month: 'short', day: 'numeric'}); svg.appendChild(t);
  }});
  const path = a => a.map((v, i) => (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(v).toFixed(1)).join('');
  const band = path(z.hi) + z.lo.map((v, i) => 'L' + x(n - 1 - i).toFixed(1) + ' ' + y(z.lo[n - 1 - i]).toFixed(1)).join('') + 'Z';
  svg.appendChild(node('path', {d: band, fill: 'var(--band)', opacity: .7}));
  svg.appendChild(node('path', {d: path(z.actual), fill: 'none', stroke: 'var(--actual)', 'stroke-width': 1.5}));
  svg.appendChild(node('path', {d: path(z.forecast), fill: 'none', stroke: 'var(--series)', 'stroke-width': 2}));
  const cross = node('line', {y1: M.t, y2: H - M.b, stroke: 'var(--ink2)', 'stroke-width': 1, visibility: 'hidden'});
  const dotA = node('circle', {r: 4, fill: 'var(--actual)', stroke: 'var(--surface)', 'stroke-width': 2, visibility: 'hidden'});
  const dotF = node('circle', {r: 4, fill: 'var(--series)', stroke: 'var(--surface)', 'stroke-width': 2, visibility: 'hidden'});
  const hit = node('rect', {x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, fill: 'transparent'});
  svg.append(cross, dotA, dotF, hit);
  const move = ev => {
    const r = svg.getBoundingClientRect(), px = ((ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left) / r.width * W;
    const i = Math.max(0, Math.min(n - 1, Math.round((px - M.l) / (W - M.l - M.r) * (n - 1))));
    for (const e of [cross, dotA, dotF]) e.setAttribute('visibility', 'visible');
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i));
    dotA.setAttribute('cx', x(i)); dotA.setAttribute('cy', y(z.actual[i]));
    dotF.setAttribute('cx', x(i)); dotF.setAttribute('cy', y(z.forecast[i]));
    tip.replaceChildren();
    const head = document.createElement('b');
    head.textContent = times[i].toLocaleString(undefined, {weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric'});
    tip.appendChild(head);
    for (const line of ['Actual: ' + fmt(z.actual[i]), 'Forecast: ' + fmt(z.forecast[i]), 'Interval: ' + fmt(z.lo[i]) + ' to ' + fmt(z.hi[i])]) {
      const d = document.createElement('div'); d.textContent = line; tip.appendChild(d);
    }
    tip.style.display = 'block';
    const left = x(i) / W * r.width;
    tip.style.left = (left > r.width / 2 ? left - tip.offsetWidth - 12 : left + 12) + 'px'; tip.style.top = '8px';
  };
  const leave = () => { tip.style.display = 'none'; for (const e of [cross, dotA, dotF]) e.setAttribute('visibility', 'hidden'); };
  hit.addEventListener('mousemove', move); hit.addEventListener('touchstart', move, {passive: true});
  hit.addEventListener('touchmove', move, {passive: true}); hit.addEventListener('mouseleave', leave);
}
draw();
let pending; window.addEventListener('resize', () => { clearTimeout(pending); pending = setTimeout(draw, 150); });
</script>
</body>
</html>
"""


def write_dashboard(payload: dict, path: Path) -> None:
    """Embed ``payload`` as JSON in the template and write it to ``path``."""
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__TITLE__", escape(payload["title"])).replace("__PAYLOAD__", data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
