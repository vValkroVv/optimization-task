CSS = """
:root {
  --bg:#0b1220; --panel:#121a2b; --line:#1e2a40;
  --text:#e7eef8; --muted:#8b9bb4;
  --ok:#6fbf73; --err:#e85d5d; --warn:#e6c35c; --accent:#5b9fd7;
}
* { box-sizing:border-box; }
html,body { margin:0; background:var(--bg); color:var(--text);
  font:13px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;
  -webkit-font-smoothing:antialiased; }
body { padding:0 24px 64px; max-width:1560px; margin:0 auto; }
a { color:var(--accent); }

h1 { font-size:20px; font-weight:650; margin:0 0 4px; letter-spacing:-.01em; }
h2 { font-size:12px; font-weight:650; margin:0 0 12px; color:var(--muted);
  text-transform:uppercase; letter-spacing:.09em; }
h3 { font-size:12px; font-weight:600; margin:0; color:var(--text);
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
h4 { font-size:12px; font-weight:650; margin:0 0 10px; color:var(--muted);
  text-transform:uppercase; letter-spacing:.07em; }
.sub { color:var(--muted); }
.muted { color:var(--muted); }

.page-head { padding:22px 0 0; }
.section-nav { display:flex; flex-wrap:wrap; gap:6px; margin:16px 0 20px;
  position:sticky; top:0; background:var(--bg); padding:10px 0;
  border-bottom:1px solid var(--line); z-index:20; }
.section-nav a, .section-nav button, .overlay-controls button { background:var(--panel);
  border:1px solid var(--line); color:var(--muted); padding:8px 16px; border-radius:8px;
  cursor:pointer; font:inherit; text-decoration:none; }
.section-nav a:hover, .section-nav button:hover, .overlay-controls button:hover {
  color:var(--text); border-color:#3d4f6f; }
.section-nav button.active { color:var(--text); border-color:var(--accent); }
.view-switch { display:inline-flex; align-items:center; gap:6px; margin-left:auto; }
.shooter-toggle { display:inline-flex; align-items:center; gap:6px; color:var(--muted);
  cursor:pointer; }
.shooter-legend { display:none; flex-basis:100%; flex-wrap:wrap; gap:4px 14px;
  font-size:11px; color:var(--text); }
.shooter-legend i { display:inline-block; width:10px; height:10px; border-radius:2px;
  margin-right:5px; vertical-align:-1px; }
.show-shooters .shooter-legend { display:flex; }
body:not(.show-shooters) .shooter-marks { display:none; }
.view-engine [data-view='node'], .view-node [data-view='engine'] { display:none; }
.report-section { scroll-margin-top:84px; }
.overlay-controls { display:flex; flex-wrap:wrap; gap:16px; align-items:center; margin-bottom:12px; }
.overlay-pick { display:inline-flex; align-items:center; gap:6px; cursor:pointer; color:var(--accent); }
details.metric > .overlay-pick { margin:0 10px; }
.overlay-legend { display:flex; flex-wrap:wrap; gap:8px 16px; margin:12px 0; }
.overlay-legend button { background:transparent; border:1px solid currentColor;
  border-radius:8px; padding:6px 10px; font:inherit; cursor:pointer; overflow-wrap:anywhere; }
.overlay-legend button.series { border-style:dashed; padding:4px 8px; font-size:11px; }
.overlay-legend button.off { opacity:.4; text-decoration:line-through; }
.legend-item { cursor:pointer; }
.legend-item.off { opacity:.35; }
g[data-line].off { display:none; }
input[type='checkbox'] { accent-color:var(--accent); }

.kpis { display:flex; flex-wrap:wrap; gap:8px; }
.kpi { background:#0e1727; border:1px solid var(--line); border-radius:10px;
  padding:9px 13px; min-width:104px; }
.kpi b { display:block; font-size:16px; font-variant-numeric:tabular-nums;
  line-height:1.25; }
.kpi span { color:var(--muted); font-size:11px; }

.panel { background:var(--panel); border:1px solid var(--line);
  border-radius:12px; padding:16px 14px 12px; margin-bottom:14px;
  position:relative; }
.panel > .muted:first-of-type { margin-bottom:10px; }
.charts { padding-bottom:8px; }

.findings { display:flex; flex-direction:column; gap:7px; }
.finding { display:flex; gap:10px; align-items:baseline; padding:9px 12px;
  border-radius:9px; border:1px solid var(--line); background:#0e1727; }
.finding .tag { font-size:10px; font-weight:700; letter-spacing:.06em;
  text-transform:uppercase; white-space:nowrap; padding-top:1px; }
.finding.err { border-color:#4a2230; background:#1b1220; }
.finding.err .tag { color:var(--err); }
.finding.warn { border-color:#40381d; background:#191607; }
.finding.warn .tag { color:var(--warn); }
.finding.ok { border-color:#20361f; background:#0d1810; }
.finding.ok .tag { color:var(--ok); }
.finding .what { color:var(--text); }
.finding .where { color:var(--muted); }

table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
th,td { text-align:left; padding:7px 9px; border-bottom:1px solid var(--line);
  vertical-align:top; }
th { color:var(--muted); font-weight:600; font-size:10px; text-transform:uppercase;
  letter-spacing:.05em; }
tbody tr:hover td { background:#162034; }
tr:last-child td { border-bottom:none; }
tr.current td { background:#16233a; }
tr.current td:first-child::after { content:' ←'; color:var(--muted); }
td.metric-name, td.mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
.scroll-x { overflow-x:auto; }
details.more > summary { cursor:pointer; list-style:none; }
details.more > summary::-webkit-details-marker { display:none; }
details.more b { color:var(--accent); font-weight:600; }
.status-ok { color:var(--ok); }
.status-error,.status-timeout { color:var(--err); }
.status-warn { color:var(--warn); }
.err-line { color:var(--err); font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
  font-size:11px; display:block; margin-top:3px; max-width:340px;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }

.tooltip { position:absolute; pointer-events:none; background:#0b1220f2;
  border:1px solid #3d4f6f; color:var(--text); padding:8px 10px;
  border-radius:8px; font-size:12px; white-space:pre; z-index:30;
  box-shadow:0 6px 20px #0008; }
.hover-line { stroke:#d7e0ee; stroke-dasharray:3 3; stroke-width:1; opacity:0; }

.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(520px,1fr));
  gap:10px; }
@media (max-width:600px) {
  body { padding:0 10px 32px; }
  .grid { grid-template-columns:minmax(0,1fr); }
}
details.metric { background:#0e1727; border:1px solid var(--line);
  border-radius:10px; position:relative; min-width:0; }
details.metric > summary { cursor:pointer; padding:9px 12px; display:flex;
  flex-wrap:wrap; align-items:baseline; gap:10px; list-style:none; }
details.metric > summary::-webkit-details-marker { display:none; }
details.metric > summary::before { content:'▾'; color:var(--muted);
  font-size:10px; }
details.metric:not([open]) > summary::before { content:'▸'; }
details.metric > summary:hover { background:#16233a; border-radius:10px; }
.chart-box { padding:0 10px 8px; position:relative; }
.chips { display:flex; flex-wrap:wrap; gap:9px; margin-left:auto;
  color:var(--muted); font-size:11px; font-variant-numeric:tabular-nums; }
.chips b { color:var(--text); font-weight:600; }

.metric-group { margin-bottom:18px; scroll-margin-top:72px; }
.group-nav { display:flex; flex-wrap:wrap; gap:6px; margin:10px 0 4px; }
.group-nav a { font-size:11px; color:var(--muted); text-decoration:none;
  border:1px solid var(--line); border-radius:999px; padding:4px 11px; }
.group-nav a:hover { color:var(--text); border-color:#3d4f6f; }
.filter { display:flex; align-items:center; gap:10px; margin:2px 0 12px; }
.filter input { flex:1; max-width:420px; background:#0e1727;
  border:1px solid var(--line); border-radius:8px; color:var(--text);
  padding:9px 12px; font:inherit; }
.filter input:focus { outline:none; border-color:#3d4f6f; }
.filter .count { color:var(--muted); font-size:11px; }
[hidden] { display:none !important; }
"""

JS = """
(function() {
  const buttons = Array.from(document.querySelectorAll('[data-view-switch]'));
  const shooters = document.getElementById('show-shooters');
  function changed() { document.dispatchEvent(new CustomEvent('trace-view')); }
  function show(view) {
    document.body.classList.remove('view-engine', 'view-node');
    document.body.classList.add('view-' + view);
    buttons.forEach(b => b.classList.toggle('active', b.dataset.viewSwitch === view));
    changed();
  }
  buttons.forEach(b => b.addEventListener('click', () => show(b.dataset.viewSwitch)));
  shooters.addEventListener('change', () => {
    document.body.classList.toggle('show-shooters', shooters.checked);
    changed();
  });
  show('engine');
  document.addEventListener('click', (ev) => {
    const item = ev.target.closest && ev.target.closest('.legend-item');
    if (item) window.traceToggleSeries(item);
  });
})();
window.traceToggleSeries = function(item) {
  const off = item.classList.toggle('off');
  item.closest('.series-panel').querySelectorAll('[data-line]').forEach(line => {
    if (line.dataset.line === item.dataset.series) line.classList.toggle('off', off);
  });
  document.dispatchEvent(new CustomEvent('trace-series'));
};
(function() {
  var box = document.getElementById('metric-filter');
  if (!box) return;
  var counter = document.getElementById('metric-filter-count');
  var cards = Array.prototype.slice.call(document.querySelectorAll('details.metric'));
  var groups = Array.prototype.slice.call(document.querySelectorAll('.metric-group'));
  function apply() {
    var q = box.value.trim().toLowerCase();
    var shown = 0;
    cards.forEach(function(card) {
      var hit = !q || (card.dataset.metric || '').indexOf(q) !== -1;
      card.hidden = !hit;
      if (hit) shown++;
    });
    groups.forEach(function(group) {
      group.hidden = !group.querySelector('details.metric:not([hidden])');
    });
    if (counter) counter.textContent = q ? shown + ' of ' + cards.length : cards.length + ' metrics';
  }
  box.addEventListener('input', apply);
  apply();
})();
(function() {
  function fmt(n) { return n == null ? '—' : (Math.abs(n) >= 100 ? n.toFixed(0) : n.toFixed(2)); }
  function nearest(points, t, stale) {
    if (!points || !points.length) return null;
    let best = points[0], d = Math.abs(points[0][0] - t);
    for (const p of points) {
      const nd = Math.abs(p[0] - t);
      if (nd < d) { best = p; d = nd; }
    }
    return d <= stale ? best : null;
  }
  document.querySelectorAll("[id^='trace-svg-']").forEach(function(svg) {
    const chartId = svg.id.slice('trace-svg-'.length);
    const dataEl = document.getElementById('trace-data-' + chartId);
    const tip = document.getElementById('tooltip-' + chartId);
    const line = document.getElementById('hover-line-' + chartId);
    if (!dataEl || !tip || !line) return;
    let data = null;
    svg.addEventListener('trace-update', (ev) => {
      data = ev.detail;
      tip.hidden = true;
      line.style.opacity = 0;
    });
    svg.addEventListener('mousemove', (ev) => {
      if (data === null) data = JSON.parse(dataEl.textContent);
      const total = data.t1 - data.t0;
      const rect = svg.getBoundingClientRect();
      const vb = svg.viewBox.baseVal;
      const x = (ev.clientX - rect.left) * vb.width / rect.width;
      const y = (ev.clientY - rect.top) * vb.height / rect.height;
      if (x < data.plotX || x > data.plotX + data.plotW) {
        tip.hidden = true; line.style.opacity = 0; return;
      }
      const t = (x - data.plotX) / data.plotW * total;
      const y1 = 8, y2 = vb.height - 24;
      line.setAttribute('x1', x); line.setAttribute('x2', x);
      line.setAttribute('y1', y1); line.setAttribute('y2', y2);
      line.style.opacity = 1;
      const hh = Math.floor(t/3600), mm = Math.floor(t%3600/60), ss = Math.floor(t%60);
      const clock = hh ? `${hh}:${String(mm).padStart(2,'0')}:${String(ss).padStart(2,'0')}` : `${mm}:${String(ss).padStart(2,'0')}`;
      const shifted = new Date((data.t0 + t + data.tzOffsetSeconds) * 1000);
      const offsetMin = data.tzOffsetSeconds / 60;
      const offsetSign = offsetMin >= 0 ? '+' : '-';
      const offsetStr = offsetSign + String(Math.floor(Math.abs(offsetMin) / 60)).padStart(2, '0')
        + String(Math.abs(offsetMin) % 60).padStart(2, '0');
      const abs = shifted.toISOString().replace('T', ' ').slice(0, 19) + ' ' + offsetStr;
      const rows = [`t = ${clock}  (${abs})`];
      for (const group of (data.hover || [])) {
        if (group.y0 !== undefined && (y < group.y0 || y > group.y1)) continue;
        for (const [name, series] of Object.entries(group.series || {})) {
          const p = nearest(series, t, data.stale);
          if (p) rows.push(`${group.prefix} ${name}: ${fmt(p[1])}${group.unit || ''}`);
        }
      }
      const live = data.events.filter(s => s.start <= t && t <= s.end).map(s => s.label);
      if (live.length) rows.push('active: ' + live.join(', '));
      tip.hidden = false;
      tip.textContent = rows.join('\\n');
      const host = svg.parentElement.getBoundingClientRect();
      tip.style.left = Math.min(ev.clientX - host.left + 14, Math.max(8, host.width - 260)) + 'px';
      tip.style.top = Math.max(8, ev.clientY - host.top - 12) + 'px';
    });
    svg.addEventListener('mouseleave', () => { tip.hidden = true; line.style.opacity = 0; });
  });
})();
(function() {
  const svg = document.getElementById('trace-svg-overlay');
  const plot = document.getElementById('overlay-plot');
  const legend = document.getElementById('overlay-legend');
  const scale = document.getElementById('overlay-shared-scale');
  const note = document.getElementById('overlay-scale-note');
  const picks = Array.from(document.querySelectorAll('[data-overlay-engine]'));
  function chartOf(pick) {
    return document.body.classList.contains('view-node') ? pick.dataset.overlayNode : pick.dataset.overlayEngine;
  }
  const plotX = 78, plotW = 1086, plotY = 20, plotH = 280;
  function element(tag, attrs, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attrs)) el.setAttribute(name, value);
    if (text !== undefined) el.textContent = text;
    plot.appendChild(el);
    return el;
  }
  function fmt(n) { return Math.abs(n) >= 100 ? n.toFixed(0) : Number(n.toFixed(2)).toString(); }
  function redraw() {
    const selected = picks.filter(pick => pick.checked).map(pick => ({
      pick: pick,
      color: `hsl(${picks.indexOf(pick) * 137.508 % 360} 65% 68%)`,
      data: JSON.parse(document.getElementById('trace-data-' + chartOf(pick)).textContent),
      items: Array.from(document.getElementById('trace-svg-' + chartOf(pick)).querySelectorAll('.legend-item'))
    }));
    plot.replaceChildren();
    legend.replaceChildren();
    document.getElementById('overlay-chart').hidden = !selected.length;
    document.getElementById('overlay-clear').disabled = !selected.length;
    scale.disabled = !selected.length || new Set(selected.map(item => item.data.hover[0].unit)).size > 1;
    if (scale.disabled) scale.checked = false;
    note.textContent = !selected.length
      ? 'Tick “Overlay” on the charts below. Time is shared; each metric has its own Y scale, shown in the legend.'
      : scale.checked
        ? 'Shared Y scale; values are in original units. Click a metric in the legend to remove it, or a series to hide or show it.'
        : 'Each metric has its own Y scale, shown in the legend; the left axis is the share of that scale. Hover for original values. Click a metric in the legend to remove it, or a series to hide or show it.';
    if (!selected.length) return;
    const first = selected[0].data;
    const total = first.t1 - first.t0;
    const ymax = Math.max(...selected.map(item => item.data.yMax));
    element('rect', {x:plotX, y:plotY, width:plotW, height:plotH, fill:'#0b1220', stroke:'#1e2a40'});
    for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
      const y = plotY + plotH * (1 - frac);
      element('line', {x1:plotX, x2:plotX + plotW, y1:y, y2:y, stroke:'#1e2a40'});
      element('text', {x:plotX - 8, y:y + 4, 'text-anchor':'end', fill:'#8b9bb4', 'font-size':11},
        scale.checked ? fmt(ymax * frac) : Math.round(frac * 100) + '%');
    }
    for (let i = 0; i <= 8; i++) {
      const x = plotX + plotW * i / 8;
      const seconds = Math.round(total * i / 8);
      const hours = Math.floor(seconds / 3600);
      const minutes = Math.floor(seconds % 3600 / 60);
      const clock = (hours ? hours + ':' + String(minutes).padStart(2, '0') : minutes)
        + ':' + String(seconds % 60).padStart(2, '0');
      element('text', {x:x, y:plotY + plotH + 16, 'text-anchor':'middle', fill:'#8b9bb4', 'font-size':10}, clock);
    }
    element('text', {x:plotX + plotW / 2, y:338, 'text-anchor':'middle', fill:'#8b9bb4', 'font-size':11},
      'active time since measurement start');
    const hover = [];
    for (const item of selected) {
      const limit = scale.checked ? ymax : item.data.yMax;
      const group = item.data.hover[0];
      const button = document.createElement('button');
      button.type = 'button';
      button.style.color = item.color;
      button.textContent = item.data.title + ' · scale: 0–' + fmt(limit) + ' ' + group.unit + ' ×';
      button.setAttribute('aria-label', 'Remove ' + item.data.title);
      button.addEventListener('click', () => { item.pick.checked = false; redraw(); });
      legend.appendChild(button);
      const hidden = new Set(item.items.filter(el => el.classList.contains('off')).map(el => el.dataset.label));
      const names = Object.keys(group.series);
      if (names.length > 1) {
        names.forEach((name, index) => {
          const toggle = document.createElement('button');
          toggle.type = 'button';
          toggle.className = 'series' + (hidden.has(name) ? ' off' : '');
          toggle.style.color = item.color;
          toggle.textContent = (index % 2 ? '┄ ' : '— ') + name;
          const source = item.items.find(el => el.dataset.label === name);
          toggle.addEventListener('click', () => window.traceToggleSeries(source));
          legend.appendChild(toggle);
        });
      }
      const series = Object.fromEntries(Object.entries(group.series).filter(([name]) => !hidden.has(name)));
      hover.push({...group, prefix:item.data.title, series:series});
      Object.entries(group.series).forEach(([name, points], index) => {
        if (hidden.has(name)) return;
        const pieces = [];
        points.forEach(([t, value], i) => {
          if (!i || t - points[i - 1][0] > item.data.gap) pieces.push([]);
          pieces[pieces.length - 1].push([plotX + t / total * plotW, plotY + plotH * (1 - value / limit)]);
        });
        for (const mapped of pieces) {
          if (mapped.length === 1) {
            element('circle', {cx:mapped[0][0], cy:mapped[0][1], r:2.5, fill:item.color});
          } else {
            element('path', {
              d:mapped.map(([x, y], i) => `${i ? 'L' : 'M'} ${x.toFixed(1)},${y.toFixed(1)}`).join(' '),
              fill:'none', stroke:item.color, 'stroke-width':1.7,
              'stroke-dasharray':index % 2 ? '5 3' : ''
            });
          }
        }
      });
    }
    if (document.body.classList.contains('show-shooters')) {
      for (const event of first.events) {
        for (const [t, dash] of [[event.start, ''], [event.end, '5 3']]) {
          const x = plotX + t / total * plotW;
          element('line', {x1:x, x2:x, y1:plotY, y2:plotY + plotH, stroke:event.color,
            'stroke-width':1.4, 'stroke-dasharray':dash});
        }
      }
    }
    svg.dispatchEvent(new CustomEvent('trace-update', {detail:{...first, plotX:plotX, plotW:plotW, hover:hover}}));
  }
  picks.forEach(pick => pick.addEventListener('change', redraw));
  document.addEventListener('trace-view', redraw);
  document.addEventListener('trace-series', redraw);
  scale.addEventListener('change', redraw);
  document.getElementById('overlay-clear').addEventListener('click', () => {
    picks.forEach(pick => { pick.checked = false; });
    redraw();
  });
  redraw();
})();
"""
