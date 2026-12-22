// Core helpers: DOM builder, icons, api, event bus, shared widgets, lightbox.

const ICONS = {
  sparkles: 'M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z M19 3v4 M21 5h-4 M5 17v4 M7 19H3',
  image: 'M3 5a2 2 0 012-2h14a2 2 0 012 2v14a2 2 0 01-2 2H5a2 2 0 01-2-2z M8.5 10a1.5 1.5 0 100-3 1.5 1.5 0 000 3 M21 15l-5-5L5 21',
  grid: 'M3 3h7v7H3z M14 3h7v7h-7z M14 14h7v7h-7z M3 14h7v7H3z',
  film: 'M4 4h16v16H4z M8 4v16 M16 4v16 M4 8h4 M4 12h4 M4 16h4 M16 8h4 M16 12h4 M16 16h4',
  star: 'M12 2l3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.8 5.8 21l1.2-6.8-5-4.9 6.9-1z',
  trash: 'M3 6h18 M8 6V4h8v2 M19 6l-1 14H6L5 6 M10 11v6 M14 11v6',
  download: 'M12 3v12 M7 10l5 5 5-5 M4 21h16',
  copy: 'M9 9h11v11H9z M5 15H4V4h11v1',
  dice: 'M4 4h16v16H4z M8.5 8.5h.01 M15.5 8.5h.01 M12 12h.01 M8.5 15.5h.01 M15.5 15.5h.01',
  play: 'M6 4l14 8-14 8z',
  pause: 'M7 4h3v16H7z M14 4h3v16h-3z',
  x: 'M6 6l12 12 M18 6L6 18',
  plus: 'M12 5v14 M5 12h14',
  layers: 'M12 2l10 5-10 5L2 7z M2 17l10 5 10-5 M2 12l10 5 10-5',
  sliders: 'M4 21v-7 M4 10V3 M12 21v-9 M12 8V3 M20 21v-5 M20 12V3 M1 14h6 M9 8h6 M17 16h6',
  arrow: 'M5 12h14 M13 6l6 6-6 6',
  refresh: 'M21 12a9 9 0 11-3-6.7 M21 3v6h-6',
  upload: 'M12 21V9 M7 14l5-5 5 5 M4 3h16',
  check: 'M5 12l5 5 10-10',
  chev: 'M6 9l6 6 6-6',
  search: 'M11 19a8 8 0 100-16 8 8 0 000 16 M21 21l-4.3-4.3',
  left: 'M15 6l-6 6 6 6',
  right: 'M9 6l6 6-6 6',
  expand: 'M15 3h6v6 M9 21H3v-6 M21 3l-7 7 M3 21l7-7',
  save: 'M5 3h11l3 3v15H5z M8 3v6h8 M8 21v-7h8v7',
  tag: 'M3 12V3h9l9 9-9 9z M7.5 7.5h.01',
  stop: 'M6 6h12v12H6z',
  zap: 'M13 2L3 14h8l-1 8 10-12h-8z',
  edit: 'M15 4l5 5L9 20H4v-5z',
  wand: 'M4 20L16 8 M14 4l1.5 3L19 8.5 15.5 10 14 13l-1.5-3L9 8.5 12.5 7z',
  clock: 'M12 21a9 9 0 100-18 9 9 0 000 18 M12 7v5l3 2',
  folder: 'M3 6a2 2 0 012-2h4l2 2h8a2 2 0 012 2v10a2 2 0 01-2 2H5a2 2 0 01-2-2z',
  cpu: 'M6 6h12v12H6z M9 9h6v6H9z M9 2v4 M15 2v4 M9 18v4 M15 18v4 M2 9h4 M2 15h4 M18 9h4 M18 15h4',
  mic: 'M12 3a3 3 0 013 3v6a3 3 0 01-6 0V6a3 3 0 013-3z M5 11a7 7 0 0014 0 M12 18v3 M9 21h6',
  up: 'M12 19V5 M5 12l7-7 7 7',
  down: 'M12 5v14 M19 12l-7 7-7-7',
};

export function icon(name, cls = '') {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('viewBox', '0 0 24 24');
  s.setAttribute('fill', name === 'play' || name === 'stop' ? 'currentColor' : 'none');
  s.setAttribute('stroke', 'currentColor');
  s.setAttribute('stroke-width', '2');
  s.setAttribute('stroke-linecap', 'round');
  s.setAttribute('stroke-linejoin', 'round');
  if (cls) s.setAttribute('class', cls);
  for (const d of (ICONS[name] || '').split(' M')) {
    const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    p.setAttribute('d', (d.startsWith('M') ? '' : 'M') + d);
    s.appendChild(p);
  }
  return s;
}

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on')) el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === 'html') el.innerHTML = v;
    else if (k in el && k !== 'list') el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  const add = (c) => {
    if (c == null || c === false) return;
    if (Array.isArray(c)) c.forEach(add);
    else el.append(c.nodeType ? c : document.createTextNode(String(c)));
  };
  kids.forEach(add);
  return el;
}

export const $ = (s, r = document) => r.querySelector(s);
export const tip = (text) => h('span', { class: 'tip', 'data-tip': text, tabindex: 0, onclick: (e) => e.stopPropagation() }, '?');
export const addTip = (acc, text) => { const hd = acc.querySelector('header'); hd.insertBefore(tip(text), hd.querySelector('.sum')); };
export const hint = (text) => h('div', { class: 'hintcard' }, icon('sparkles'), h('span', {}, text));
export const clear = (el) => { while (el.firstChild) el.removeChild(el.firstChild); return el; };
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

export async function api(path, opts = {}) {
  const init = { method: opts.method || 'GET', headers: {} };
  if (opts.body !== undefined) {
    init.body = JSON.stringify(opts.body);
    init.headers['Content-Type'] = 'application/json';
  }
  const r = await fetch(path, init);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = j.detail || msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}

// ------------------------------------------------------------------ bus + state
export const bus = {
  m: {},
  on(t, f) { (this.m[t] ||= []).push(f); },
  emit(t, d) { (this.m[t] || []).forEach((f) => f(d)); },
};
export const S = { lib: null, status: null, jobs: {} };
export const actions = {};          // filled by main.js: reuse, img2img, goto

export const thumbUrl = (id) => `/lib/thumbs/${id}.webp`;
export const fileUrl = (rec) => `/lib/images/${rec.file}`;
export const fmtTime = (t) => new Date(t * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });

export function connectWS() {
  const go = () => {
    const ws = new WebSocket(`ws://${location.host}/ws`);
    let wasOpen = false;
    ws.onopen = () => { if (wasOpen) bus.emit('ws_up', {}); wasOpen = true; window.__wsDown = false; };
    ws.onmessage = (e) => {
      const ev = JSON.parse(e.data);
      if (ev.type === 'job') S.jobs[ev.job.id] = ev.job;
      bus.emit(ev.type, ev);
      bus.emit('*', ev);
    };
    ws.onclose = () => { if (!window.__wsDown) { window.__wsDown = true; bus.emit('ws_down', {}); } setTimeout(go, 1500); };
  };
  go();
}

// ------------------------------------------------------------------ toast
export function toast(msg, kind = 'ok') {
  const box = $('#toasts');
  const t = h('div', { class: `toast ${kind}` }, icon(kind === 'err' ? 'x' : 'check'), msg);
  box.append(t);
  setTimeout(() => { t.style.transition = '.3s'; t.style.opacity = 0; setTimeout(() => t.remove(), 300); }, kind === 'err' ? 5200 : 2200);
}

export async function copy(text, note = 'Copied') {
  try { await navigator.clipboard.writeText(text); toast(note); } catch { toast('Copy failed', 'err'); }
}

// ------------------------------------------------------------------ widgets
export function field(label, el, hint, valEl, tipText) {
  return h('label', { class: 'f' },
    label ? h('div', { class: 'lbl' }, h('span', {}, label, tipText ? tip(tipText) : null), valEl || null) : null, el,
    hint ? h('div', { class: 'hint' }, hint) : null);
}

export function slider({ label, min, max, step = 1, value, fmt = (v) => v, onInput, hint, tip: tipText }) {
  const val = h('span', { class: 'val' }, fmt(value));
  const inp = h('input', { type: 'range', min, max, step, value });
  const paint = () => inp.style.setProperty('--p', `${((inp.value - min) / (max - min)) * 100}%`);
  inp.addEventListener('input', () => { paint(); val.textContent = fmt(+inp.value); onInput && onInput(+inp.value); });
  paint();
  const wrap = field(label, inp, hint, val, tipText);
  wrap.set = (v) => { inp.value = v; paint(); val.textContent = fmt(+v); };
  wrap.hintEl = wrap.querySelector('.hint');
  return wrap;
}

export function seg(options, value, onChange) {
  const el = h('div', { class: 'seg' });
  const draw = (v) => {
    clear(el);
    options.forEach(([val, label]) => el.append(h('button', {
      class: val === v ? 'on' : '', type: 'button',
      onclick: () => { draw(val); onChange(val); },
    }, label)));
  };
  draw(value);
  el.set = draw;
  return el;
}

export function toggle(label, value, onChange, hint) {
  const el = h('div', { class: `switch ${value ? 'on' : ''}` }, h('span', {}, label), h('span', { class: 'tg' }));
  el.addEventListener('click', () => { el.classList.toggle('on'); onChange(el.classList.contains('on')); });
  el.set = (v) => el.classList.toggle('on', !!v);
  if (!hint) return el;
  const wrap = h('div', {}, el, h('div', { class: 'hint' }, hint));
  wrap.set = el.set;
  return wrap;
}

export function accordion(title, ic, body, open = false, sum) {
  const sumEl = h('span', { class: 'sum' }, sum || '');
  const el = h('section', { class: `acc ${open ? 'open' : ''}` },
    h('header', { onclick: () => el.classList.toggle('open') }, icon(ic), title, sumEl, icon('chev', 'chev')),
    h('div', { class: 'body' }, body));
  el.sum = (t) => { sumEl.textContent = t; };
  return el;
}

// Style stack browser shared by Create and Storyboard. `arr` = [{id,weight}] mutated in place.
export function styleBrowser(arr, onChange) {
  const byId = Object.fromEntries(S.lib.styles.map((s) => [s.id, s]));
  let cat = S.lib.categories[0];
  const tabs = h('div', { class: 'chips' });
  const grid = h('div', { class: 'stylegrid' });
  const active = h('div', { class: 'active-styles' });
  const root = h('div', { class: 'stack', style: { gap: '10px' } }, tabs, grid, active);

  const draw = () => {
    clear(tabs); clear(grid); clear(active);
    S.lib.categories.forEach((c) => tabs.append(h('span', { class: `chip cat ${c === cat ? 'on' : ''}`, onclick: () => { cat = c; draw(); } }, c)));
    S.lib.styles.filter((s) => s.cat === cat).forEach((s) => {
      const on = arr.some((a) => a.id === s.id);
      grid.append(h('span', { class: `chip ${on ? 'on' : ''}`, title: s.text, onclick: () => {
        const i = arr.findIndex((a) => a.id === s.id);
        if (i >= 0) arr.splice(i, 1); else arr.push({ id: s.id, weight: 1 });
        draw(); onChange();
      } }, s.name));
    });
    arr.forEach((a, i) => {
      const s = byId[a.id]; if (!s) return;
      const w = h('input', { type: 'range', min: .4, max: 1.8, step: .05, value: a.weight });
      const em = h('em', {}, a.weight.toFixed(2));
      const paint = () => w.style.setProperty('--p', `${((w.value - .4) / 1.4) * 100}%`);
      paint();
      w.addEventListener('input', () => { a.weight = +w.value; em.textContent = a.weight.toFixed(2); paint(); onChange(); });
      active.append(h('div', { class: 'as-row' },
        h('div', { class: 'n', title: s.text }, s.name, em), w,
        h('button', { title: 'Remove', onclick: () => { arr.splice(i, 1); draw(); onChange(); } }, icon('x'))));
    });
  };
  root.redraw = draw;
  draw();
  return root;
}

export const styleText = (arr) => arr.map((a) => {
  const s = S.lib.styles.find((x) => x.id === a.id);
  return s ? { text: s.text, weight: a.weight, name: s.name } : null;
}).filter(Boolean);

export function tokenCounter(getText, el) {
  let t;
  return () => {
    clearTimeout(t);
    t = setTimeout(async () => {
      try {
        const r = await api('/api/tokens', { method: 'POST', body: { text: getText() } });
        el.textContent = `${r.tokens} / ${r.limit} tokens`;
        el.classList.toggle('warn', r.tokens > r.limit);
        el.title = r.tokens > r.limit ? 'Tokens past 75 are ignored by the model — shorten, or move key details earlier.' : '';
      } catch { /* engine not up */ }
    }, 250);
  };
}

// ------------------------------------------------------------------ quality loop controls
export const QDEFAULT = () => ({ enabled: false, regions: ['face', 'hand'], strength: 0.5, tries: 3, verify: 'metrics', best_of: 1, leash: 6.5,
  criteria: {}, scope: 'failing', attempts: 3, time_budget: 240 });

const RULE_PRESETS = {
  hand: [
    ['Exactly 5 fingers', { type: 'count', what: 'fingers', min: 5, max: 5 }],
    ['4–5 fingers (allows a hidden one)', { type: 'count', what: 'fingers', min: 4, max: 5 }],
    ['No merged, doubled or extra fingers', { type: 'yesno', question: 'Does this hand have any fingers that are merged together, doubled, or extra?', expect: false }],
    ['Looks natural, not melted', { type: 'yesno', question: 'Does this hand look natural and anatomically plausible?', expect: true }],
  ],
  face: [
    ['Two eyes', { type: 'count', what: 'eyes', min: 2, max: 2 }],
    ['Eyes match each other', { type: 'yesno', question: 'Are both eyes the same size, at the same height, and looking the same direction?', expect: true }],
    ['Nose and mouth clearly formed', { type: 'yesno', question: 'Are the nose and mouth clearly formed and undistorted?', expect: true }],
  ],
  foot: [
    ['5 toes', { type: 'count', what: 'toes', min: 5, max: 5 }],
    ['Looks natural', { type: 'yesno', question: 'Does this foot look natural and anatomically plausible?', expect: true }],
  ],
};
const ruleText = (r) => (r.type === 'count' ? `${r.what}: ${r.min === r.max ? r.min : `${r.min}–${r.max}`}` : `${r.question} → ${r.expect ? 'yes' : 'no'}`);

export function qualityControls(Q, onChange) {
  Object.assign(Q, { ...QDEFAULT(), ...Q });
  const root = h('div', { class: 'stack' });
  const status = h('div', { class: 'hint' }, 'Checking for a vision model…');
  api('/api/inspector').then((i) => {
    status.innerHTML = i.available ? `Vision model: <b>${i.model}</b> (via Ollama) — locates faces, hands and feet.` : 'No vision-capable Ollama model found — only faces can be located (OpenCV), hands are skipped.';
    status.classList.toggle('warn', !i.available);
  }).catch(() => { status.textContent = 'Ollama not reachable — faces only (OpenCV).'; status.classList.add('warn'); });
  const draw = () => {
    clear(root);
    const kinds = h('div', { class: 'chips' }, [['face', 'Faces'], ['hand', 'Hands'], ['foot', 'Feet']].map(([k, l]) => h('span', {
      class: `chip ${Q.regions.includes(k) ? 'on' : ''}`,
      onclick: () => { const i = Q.regions.indexOf(k); if (i >= 0) Q.regions.splice(i, 1); else Q.regions.push(k); draw(); onChange(); },
    }, l)));
    root.append(
      toggle('Inspect & repair after generating', Q.enabled, (v) => { Q.enabled = v; onChange(); }, 'A vision model finds faces and hands; each is re-rendered at full resolution and blended back, then checked so a repair can never drift far from the original. Originals are kept (open the result to compare).'),
      field('Regions to repair', kinds),
      slider({ label: 'Repair intensity', min: .3, max: .62, step: .02, value: Q.strength, fmt: (v) => v.toFixed(2), onInput: (v) => { Q.strength = v; onChange(); }, hint: 'Faces use a gentler 72% of this so identity is kept. Above ~0.6 repairs start to hallucinate extra fingers and ghosts.' }),
      slider({ label: 'Change limit', min: 3, max: 10, step: .5, value: Q.leash, fmt: (v) => v.toFixed(1), onInput: (v) => { Q.leash = v; onChange(); }, hint: 'Maximum drift from the original a repair may have. Lower = more conservative.' }),
      field('Verification', seg([['metrics', 'Fast'], ['vision', 'Careful']], Q.verify, (v) => { Q.verify = v; onChange(); }),
        'Fast: structure metrics only (~1 s per region). Careful: also asks the vision model to compare before/after in both orders (5–10× slower; abstains when unsure).'),
      slider({ label: 'Best of N (whole image)', min: 1, max: 4, value: Q.best_of, onInput: (v) => { Q.best_of = v; onChange(); }, hint: 'Render N candidates and let the vision model pick (a challenger must win in both orders). Adds ~10 s per extra candidate.' }),
      criteriaSection(),
      status);
  };
  const addCustom = (kind) => {
    const f = { type: 'count', what: kind === 'face' ? 'eyes' : 'fingers', min: 5, max: 5, question: '', expect: true };
    const body = h('div', { class: 'stack' });
    const drawForm = () => {
      clear(body);
      body.append(seg([['count', 'Count something'], ['yesno', 'Yes / no question']], f.type, (v) => { f.type = v; drawForm(); }));
      if (f.type === 'count') {
        const what = h('input', { type: 'text', value: f.what, oninput: () => { f.what = what.value; } });
        body.append(field('What to count', what, `e.g. fingers, toes, eyes — asked about one ${kind} crop`),
          h('div', { class: 'grid2' }, slider({ label: 'At least', min: 0, max: 10, value: f.min, onInput: (v) => { f.min = v; } }), slider({ label: 'At most', min: 0, max: 10, value: f.max, onInput: (v) => { f.max = v; } })));
      } else {
        const q = h('textarea', { style: { minHeight: '64px' }, placeholder: 'e.g. Is the thumb on the correct side of the hand?', oninput: () => { f.question = q.value; } });
        body.append(field('Question about the crop', q), seg([[true, 'Must be YES'], [false, 'Must be NO']], f.expect, (v) => { f.expect = v; }));
      }
    };
    drawForm();
    const m = modal(h('div', {}, h('h2', {}, `Custom ${kind} rule`), body, h('div', { class: 'foot' },
      h('button', { class: 'btn', onclick: () => m.close() }, 'Cancel'),
      h('button', { class: 'btn primary', onclick: () => {
        if (f.type === 'yesno' && !f.question.trim()) return toast('Write the question first', 'err');
        (Q.criteria[kind] ||= []).push(f.type === 'count' ? { type: 'count', what: f.what || 'items', min: Math.min(f.min, f.max), max: Math.max(f.min, f.max), enabled: true } : { type: 'yesno', question: f.question.trim(), expect: f.expect, enabled: true });
        m.close(); draw(); onChange();
      } }, 'Add rule'))));
  };
  const criteriaSection = () => {
    const kinds = ['hand', 'face', 'foot'].filter((k) => Q.regions.includes(k));
    const any = kinds.some((k) => (Q.criteria[k] || []).some((r) => r.enabled !== false));
    const box = h('div', { class: 'critbox' },
      h('div', { class: 'lbl' }, h('span', {}, 'Acceptance criteria'), h('span', { class: 'val' }, any ? 'active' : 'optional')),
      h('div', { class: 'hint', style: { marginTop: 0 } }, 'Define what “fixed” means. A region only counts as fixed when the vision model confirms every rule on two agreeing views (normal, mirrored, zoomed). Unclear answers are “unsure” — never a pass.'));
    kinds.forEach((k) => {
      const rules = Q.criteria[k] ||= [];
      const sel = h('select', { class: 'rulesel', onchange: () => {
        if (!sel.value) return;
        if (sel.value === 'custom') addCustom(k); else { rules.push({ ...RULE_PRESETS[k][+sel.value][1], enabled: true }); draw(); onChange(); }
      } }, h('option', { value: '' }, '+ Add rule…'), RULE_PRESETS[k].map(([l], i) => h('option', { value: i }, l)), h('option', { value: 'custom' }, 'Custom…'));
      box.append(h('div', { class: 'critkind' }, h('b', {}, `${k}s`),
        rules.map((r, i) => h('div', { class: `critrule ${r.enabled === false ? 'off' : ''}` },
          h('span', { class: `chip ${r.enabled === false ? '' : 'on'}`, title: 'Enable / disable', onclick: () => { r.enabled = r.enabled === false; draw(); onChange(); } }, r.enabled === false ? 'off' : 'on'),
          h('span', { class: 'rt' }, ruleText(r)),
          h('button', { class: 'btn ghost sm icon', title: 'Remove', onclick: () => { rules.splice(i, 1); draw(); onChange(); } }, icon('x')))),
        sel));
    });
    if (any) {
      box.append(
        field('When regions meet the rules…', seg([['failing', 'Only fix failing'], ['all', 'Polish all']], Q.scope, (v) => { Q.scope = v; onChange(); }),
          'Only fix failing: regions already confirmed OK are left untouched (fastest, least risk). Polish all: every region is re-rendered, but only kept if it still meets the rules.'),
        slider({ label: 'Attempts per failing region', min: 1, max: 6, value: Q.attempts, onInput: (v) => { Q.attempts = v; onChange(); }, hint: 'Each attempt is a new render that is re-checked against the rules.' }),
        slider({ label: 'Time budget per image', min: 60, max: 600, step: 30, value: Q.time_budget, fmt: (v) => `${v}s`, onInput: (v) => { Q.time_budget = v; onChange(); }, hint: 'The reasoning vision model needs ~10–40 s per answer, so checking one region takes 30–90 s. When the budget is used up the remaining regions are left as they are.' }));
    }
    return box;
  };
  draw();
  root.redraw = draw;
  return root;
}

// ------------------------------------------------------------------ lightbox
let LB = null;
export async function openLightbox(items, index, ctx = {}) {
  closeLightbox();
  const ov = h('div', { class: 'overlay on', onclick: (e) => { if (e.target === ov) closeLightbox(); } });
  const media = h('div', { class: 'lb-media' });
  const side = h('div', { class: 'lb-side' });
  const box = h('div', { class: 'card lightbox' }, media, side);
  ov.append(box);
  document.body.append(ov);
  LB = { ov, i: index, items };

  const rec = async () => {
    let r = LB.items[LB.i];
    if (typeof r === 'string') r = LB.items[LB.i] = await api(`/api/images/${r}`);
    return r;
  };
  const show = async () => {
    const r = await rec();
    clear(media); clear(side);
    const url = fileUrl(r);
    media.classList.toggle('alpha', ['asset', 'sheet'].includes(r.kind));   // checkerboard behind transparency
    const imgEl = r.file.endsWith('.mp4') ? h('video', { src: url, controls: true, autoplay: true, loop: true }) : h('img', { src: url });
    media.append(imgEl);
    const overlay = h('div', { class: 'detlayer' });
    media.append(overlay);
    const placeOverlay = () => { Object.assign(overlay.style, { left: `${imgEl.offsetLeft}px`, top: `${imgEl.offsetTop}px`, width: `${imgEl.offsetWidth}px`, height: `${imgEl.offsetHeight}px` }); };
    imgEl.addEventListener('load', placeOverlay); window.addEventListener('resize', placeOverlay); setTimeout(placeOverlay, 60);
    const drawBoxes = (boxes) => { clear(overlay); boxes.forEach((b) => overlay.append(h('div', { class: `detbox ${b.status || ''}`, style: { left: `${b.x1 * 100}%`, top: `${b.y1 * 100}%`, width: `${(b.x2 - b.x1) * 100}%`, height: `${(b.y2 - b.y1) * 100}%` } }, h('span', {}, b.label)))); placeOverlay(); };
    if (LB.items.length > 1) {
      media.append(
        h('button', { class: 'btn icon lb-nav l', onclick: () => { LB.i = (LB.i - 1 + LB.items.length) % LB.items.length; show(); } }, icon('left')),
        h('button', { class: 'btn icon lb-nav r', onclick: () => { LB.i = (LB.i + 1) % LB.items.length; show(); } }, icon('right')));
    }
    const p = r.params || {};
    const stars = h('div', { class: 'stars' });
    const drawStars = () => { clear(stars); for (let i = 1; i <= 5; i++) stars.append(h('button', { class: i <= r.rating ? 'on' : '', onclick: async () => { r.rating = r.rating === i ? 0 : i; await api(`/api/images/${r.id}`, { method: 'PATCH', body: { rating: r.rating } }); drawStars(); ctx.onChange && ctx.onChange(r); } }, icon('star'))); };
    drawStars();
    const tags = h('input', { type: 'text', placeholder: 'add tags, comma separated', value: (r.tags || []).join(', '),
      onchange: async () => { r.tags = tags.value.split(',').map((s) => s.trim()).filter(Boolean); await api(`/api/images/${r.id}`, { method: 'PATCH', body: { tags: r.tags } }); toast('Tags saved'); ctx.onChange && ctx.onChange(r); } });
    const favBtn = h('button', { class: `btn ${r.fav ? 'on' : ''}`, onclick: async () => { r.fav = !r.fav; await api(`/api/images/${r.id}`, { method: 'PATCH', body: { fav: r.fav } }); favBtn.classList.toggle('on', r.fav); ctx.onChange && ctx.onChange(r); } }, icon('star'), 'Favorite');
    const generated = r.kind === 'image' || r.kind === 'keyframe' || r.kind === 'frame';
    const rf = (r.params || {}).refine;
    let showing = false;
    const detBtn = h('button', { class: 'btn sm', onclick: async () => {
      showing = !showing; detBtn.classList.toggle('on', showing);
      if (!showing) return clear(overlay);
      if (rf) return drawBoxes(rf.regions.map((g) => ({ x1: g.box[0] / r.w, y1: g.box[1] / r.h, x2: g.box[2] / r.w, y2: g.box[3] / r.h, label: `${g.kind} · ${g.status}`, status: g.status })));
      detBtn.disabled = true;
      try { const d = await api('/api/inspect', { method: 'POST', body: { id: r.id } }); drawBoxes(d.regions.map((g) => ({ x1: g.box[0], y1: g.box[1], x2: g.box[2], y2: g.box[3], label: g.kind }))); if (d.source === 'opencv') toast('Vision model unavailable — OpenCV faces only', 'err'); }
      catch (e) { toast(e.message, 'err'); }
      detBtn.disabled = false;
    } }, icon('search'), rf ? 'Show repairs' : 'Locate faces & hands');
    let before = null;
    const baBtn = r.parent ? h('button', { class: 'btn sm', title: 'Hold to see the version before repair', onpointerdown: async () => {
      before ||= await api(`/api/images/${r.parent}`).catch(() => null);
      if (before && before.kind === 'raw') imgEl.src = fileUrl(before);
    }, onpointerup: () => { imgEl.src = url; }, onpointerleave: () => { imgEl.src = url; } }, icon('left'), 'Hold: before') : null;
    const report = rf ? h('div', { class: 'qreport' },
      h('div', { class: 'qhead' }, `${rf.fixed} repaired${rf.ok ? ` · ${rf.ok} already fine` : ''}${rf.unmet ? ` · ${rf.unmet} unmet` : ''}`, h('span', {}, `${rf.detector} · ${rf.verify} · ${(rf.ms / 1000).toFixed(1)}s`)),
      rf.regions.map((g) => {
        const ev = g.final || g.baseline;
        return h('div', { class: `qrow ${g.status}` }, h('b', {}, g.kind), h('span', {},
          g.status === 'fixed' ? `fixed @ ${g.strength}${g.verdict && g.verdict !== 'metrics' ? ` · ${g.verdict}` : ''}` : g.reason || g.status,
          ev ? ev.rules.map((x) => h('em', { class: x.ok === true ? 'pass' : x.ok === false ? 'fail' : 'unsure', title: `votes: ${x.votes.map((v) => (v === null ? '–' : v)).join(', ')}` }, `${x.ok === true ? '✓' : x.ok === false ? '✗' : '?'} ${x.label}${x.value !== null ? ` = ${x.value}` : ''}`)) : null));
      }),
      (r.params.best_of ? h('div', { class: 'qrow' }, h('b', {}, 'best-of'), h('span', {}, `picked candidate ${r.params.best_of.picked} of ${r.params.best_of.n}`)) : null)) : null;
    side.append(
      h('div', { class: 'row' }, h('h3', { style: { flex: 1 } }, `${r.kind} · ${r.w}×${r.h}`), h('button', { class: 'btn icon ghost', onclick: closeLightbox }, icon('x'))),
      h('div', { class: 'prompt' }, r.prompt || '—'),
      ...(report ? [report] : []),
      h('div', { class: 'row', style: { flexWrap: 'wrap' } },
        h('button', { class: 'btn sm', onclick: () => copy(r.prompt, 'Prompt copied') }, icon('copy'), 'Prompt'),
        generated && r.kind === 'image' ? h('button', { class: 'btn sm primary', onclick: () => { closeLightbox(); actions.reuse(r); } }, icon('refresh'), 'Reuse settings') : null,
        r.kind !== 'anim' ? h('button', { class: 'btn sm', onclick: () => { closeLightbox(); actions.img2img(r); } }, icon('wand'), 'Img2img') : null,
        ['image', 'keyframe', 'frame', 'raw', 'cast'].includes(r.kind) ? h('button', { class: 'btn sm', title: 'Open in the Edit view: paint, extend, upscale, grade', onclick: () => { closeLightbox(); actions.edit(r); } }, icon('edit'), 'Edit') : null,
        ['image', 'keyframe', 'frame'].includes(r.kind) ? h('button', { class: 'btn sm', title: 'Find faces and hands and re-render them', onclick: () => { closeLightbox(); actions.refine([r.id]); } }, icon('sparkles'), 'Repair') : null,
        ['image', 'keyframe', 'frame', 'raw', 'cast'].includes(r.kind) ? detBtn : null, baBtn),
      h('div', { class: 'row' }, favBtn, stars),
      h('dl', { class: 'kv' },
        r.seed != null ? [h('dt', {}, 'Seed'), h('dd', {}, String(r.seed))] : null,
        p.steps ? [h('dt', {}, 'Steps'), h('dd', {}, `${p.steps} · ${p.scheduler || ''}`)] : null,
        p.guidance != null ? [h('dt', {}, 'Guidance'), h('dd', {}, String(p.guidance))] : null,
        r.gen_ms ? [h('dt', {}, 'Time'), h('dd', {}, `${r.gen_ms} ms`)] : null,
        p.strength && p.has_init ? [h('dt', {}, 'Img2img'), h('dd', {}, `strength ${p.strength}`)] : null,
        p.hires && p.hires.enabled ? [h('dt', {}, 'Hires'), h('dd', {}, `×${p.hires.scale} @ ${p.hires.strength}`)] : null,
        [h('dt', {}, 'Created'), h('dd', {}, fmtTime(r.created))]),
      field('Tags', tags),
      h('div', { class: 'row', style: { marginTop: 'auto' } },
        h('a', { class: 'btn', href: url, download: r.file, style: { textDecoration: 'none', flex: 1 } }, icon('download'), 'Download'),
        h('button', { class: 'btn danger', onclick: async () => {
          if (!confirm('Move this image to trash?')) return;
          await api(`/api/images/${r.id}`, { method: 'DELETE' });
          LB.items.splice(LB.i, 1); ctx.onDelete && ctx.onDelete(r);
          if (!LB.items.length) closeLightbox(); else { LB.i %= LB.items.length; show(); }
        } }, icon('trash'))));
  };
  await show();
}

export function closeLightbox() { if (LB) { LB.ov.remove(); LB = null; } }
export const lightboxOpen = () => !!LB;
export function lightboxStep(d) { if (LB && LB.items.length > 1) { document.querySelectorAll('.lb-nav')[d < 0 ? 0 : 1]?.click(); } }

// generic modal
export function modal(content, wide = false) {
  const ov = h('div', { class: 'overlay on', onclick: (e) => { if (e.target === ov) ov.remove(); } },
    h('div', { class: `card modal ${wide ? 'wide' : ''}` }, content));
  document.body.append(ov);
  ov.close = () => ov.remove();
  return ov;
}
