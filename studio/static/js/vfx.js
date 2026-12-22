import { h, icon, api, clear, toast, field, slider, seg, toggle, accordion, thumbUrl, fileUrl, openLightbox } from './core.js';

// VFX tab: GPU-rendered 3D effects from the vork engine (github.com/voyager-so/vork). Same tools the MCP server exposes as make_vfx.
const PRESETS = [
  ['fire', 'Fire', 'A bonfire: volumetric flame and smoke'],
  ['torch', 'Torch', 'A small, tall flame'],
  ['smoke', 'Smoke', 'A soft rising plume'],
  ['candle', 'Candle', 'A tiny steady flame'],
  ['campfire', 'Campfire', 'Three merged flames, wide'],
  ['inferno', 'Inferno', 'A large roaring blaze'],
  ['steam', 'Steam', 'Bright, fast-fading vapour'],
  ['dark_smoke', 'Dark smoke', 'Thick soot plume'],
];
const COLORS = ['', 'red', 'blue', 'green', 'purple', 'cyan', 'gold', 'pink', 'white'];

export function initVfx(root) {
  const st = { preset: 'fire', color: '', frames: 16, size: 256, fps: 12, loop: true, exposure: null, samples: 24, seed: '', busy: false, status: null, custom: false };
  const statusBox = h('div', { class: 'tiny', style: { minHeight: '18px' } });
  const resultsBox = h('div', { class: 'vresults' });
  const sceneBox = h('textarea', { class: 'vscript', rows: 10, placeholder: '{"version":2,"nodes":[…],"render":{"resolution":[512,512]}}\nAny vork scene JSON. See the vork docs: vork help index.' });
  const simsBox = h('textarea', { rows: 3, placeholder: 'optional simulators, e.g. [{"solver":"smoke","options":{…}}]' });
  const genBtn = h('button', { class: 'btn primary lg', onclick: () => generate() }, icon('zap'), 'Render with vork');
  const colorRow = h('div', { class: 'chips' });
  const presetRow = h('div', { class: 'chips' });

  const drawPresets = () => {
    clear(presetRow);
    PRESETS.forEach(([k, label, tip]) => presetRow.append(h('span', { class: `chip ${!st.custom && st.preset === k ? 'on' : ''}`, title: tip, onclick: () => { st.custom = false; st.preset = k; drawPresets(); sync(); } }, label)));
    presetRow.append(h('span', { class: `chip ${st.custom ? 'on' : ''}`, title: 'Render your own vork scene JSON', onclick: () => { st.custom = true; drawPresets(); sync(); } }, 'Custom scene'));
  };
  const drawColors = () => {
    clear(colorRow);
    COLORS.forEach((c) => colorRow.append(h('span', { class: `chip ${st.color === c ? 'on' : ''}`, onclick: () => { st.color = c; drawColors(); } }, c || 'natural')));
  };
  const sceneField = field('Scene JSON', sceneBox, 'Rendered on a transparent background. One frame gives a PNG, more give a sprite sheet and GIF.');
  const simsField = field('Simulators', simsBox, 'Run before rendering, in order: smoke, particles, rigid, soft.');
  const colorField = field('Tint', colorRow, 'Fire is physically orange; this retints the render.');
  const sync = () => {
    sceneField.style.display = simsField.style.display = st.custom ? '' : 'none';
    colorField.style.display = st.custom ? 'none' : '';
  };

  const controls = h('div', { class: 'controls' }, h('div', { class: 'scroll' },
    accordion('Effect', 'zap', h('div', {}, field('Preset', presetRow), colorField, sceneField, simsField), true),
    accordion('Output', 'sliders', h('div', {},
      slider({ label: 'Frames', min: 1, max: 48, step: 1, value: st.frames, onInput: (v) => { st.frames = v; }, hint: '1 renders a single still.' }),
      slider({ label: 'Size', min: 64, max: 1024, step: 32, value: st.size, fmt: (v) => `${v}px`, onInput: (v) => { st.size = v; }, hint: 'Long side of each frame.' }),
      slider({ label: 'Frame rate', min: 4, max: 30, step: 1, value: st.fps, fmt: (v) => `${v} fps`, onInput: (v) => { st.fps = v; } }),
      toggle('Seamless loop', true, (v) => { st.loop = v; }, 'Cross-fades the end into the start (presets).')), true),
    accordion('Quality', 'cpu', h('div', {},
      slider({ label: 'Samples', min: 4, max: 128, step: 4, value: st.samples, onInput: (v) => { st.samples = v; }, hint: 'More samples = less grain, slower.' }),
      slider({ label: 'Exposure', min: -3, max: 2, step: 0.1, value: -1, fmt: (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)} EV`, onInput: (v) => { st.exposure = v; }, hint: 'Touch to override the preset exposure.' }),
      field('Seed', h('input', { type: 'text', placeholder: 'random', oninput: (e) => { st.seed = e.target.value.trim(); } }))), false)));

  const card = (rec) => h('div', { class: 'vcard' },
    h('img', { class: 'wf', src: rec.kind === 'anim' ? fileUrl(rec) : thumbUrl(rec.id), style: { background: '#000', objectFit: 'contain', cursor: 'zoom-in' }, onclick: () => openLightbox([rec], 0) }),
    h('div', { class: 'vbody' }, h('b', {}, (rec.params && rec.params.preset) || rec.prompt || 'vork render'),
      h('div', { class: 'tiny' }, `${rec.w}×${rec.h} · ${rec.kind === 'anim' ? 'GIF preview' : ((rec.params && rec.params.frames) ? `${rec.params.frames}-frame sprite sheet` : 'image')}`)));

  async function generate() {
    if (st.busy) return;
    const body = { frames: st.frames, size: st.size, fps: st.fps, loop: st.loop, samples: st.samples };
    if (st.exposure !== null) body.exposure = st.exposure;
    if (st.seed !== '' && !Number.isNaN(+st.seed)) body.seed = +st.seed;
    if (st.custom) {
      try { body.scene = JSON.parse(sceneBox.value); if (simsBox.value.trim()) body.sims = JSON.parse(simsBox.value); } catch (e) { toast(`Scene JSON: ${e.message}`, 'err'); return; }
    } else { body.preset = st.preset; if (st.color) body.color = st.color; }
    st.busy = true; genBtn.disabled = true;
    try {
      const j = await api('/api/game/vork/render', { method: 'POST', body });
      toast('Rendering on the GPU with vork… the first run compiles shaders and can take a few minutes.');
      let v = j;
      while (!['done', 'error', 'cancelled'].includes(v.state)) {
        await new Promise((r) => setTimeout(r, 1500));
        v = await api(`/api/jobs/${j.id}`);
        statusBox.textContent = v.message || '';
      }
      if (v.state !== 'done') throw new Error(v.error || v.state);
      statusBox.textContent = '';
      const recs = await Promise.all(v.results.map((id) => api(`/api/images/${id}`)));
      recs.reverse().forEach((r) => resultsBox.prepend(card(r)));
    } catch (e) { toast(e.message, 'err'); statusBox.textContent = ''; } finally { st.busy = false; genBtn.disabled = false; }
  }

  const stage = h('div', { class: 'stage' },
    h('div', { class: 'sectionh' }, 'GPU VFX (vork)'),
    h('div', { class: 'row', style: { margin: '10px 0' } }, genBtn, statusBox),
    h('div', { class: 'sectionh' }, 'Renders'), resultsBox);
  root.append(controls, stage);

  const boot = async () => {
    try {
      st.status = await api('/api/game/vork/status');
      if (!st.status.installed) { statusBox.textContent = 'vork is not installed — run: npm install -g @voyager-so/vork  then  vork setup'; genBtn.disabled = true; }
      else statusBox.textContent = st.status.version || '';
    } catch (e) { statusBox.textContent = e.message; }
    const old = await api('/api/images?kind=asset,anim&tag=vork&limit=12').catch(() => ({ items: [] }));
    old.items.reverse().forEach((r) => resultsBox.prepend(card(r)));
  };
  drawPresets(); drawColors(); sync(); boot();
  return { show: () => {} };
}
