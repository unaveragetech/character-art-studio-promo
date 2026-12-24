import {
  S, h, icon, api, bus, clear, clamp, toast, copy, field, slider, seg, toggle, accordion, styleBrowser, styleText,
  tokenCounter, thumbUrl, fileUrl, openLightbox, actions, qualityControls, QDEFAULT, addTip,
} from './core.js';

const KEY = 'cas.create.v2';
const DEFAULTS = () => ({
  prompt: S.lib.examples[0], styles: [{ id: 'painterly', weight: 1 }, { id: 'rim', weight: 1 }],
  negative: S.lib.negative, width: 512, height: 512, steps: 2, guidance: 0, scheduler: 'euler_a', clip_skip: 1,
  seed_mode: 'random', seed: '', count: 4, matrix: false, strength: 0.65, init: null,
  hires: { enabled: false, scale: 1.5, strength: 0.45 }, quality: QDEFAULT(), face_detail: false,
});
const SIZES = [['Square', 512, 512], ['Portrait', 448, 576], ['Tall', 384, 640], ['Landscape', 576, 448], ['Wide', 640, 384], ['Cinema', 768, 320]];

export function initCreate(root) {
  let C = DEFAULTS();
  try { C = { ...C, ...JSON.parse(localStorage.getItem(KEY) || '{}') }; } catch { /* first run */ }
  C.hires = { ...DEFAULTS().hires, ...(C.hires || {}) };
  // settings saved for another model (or before models could be switched) carry that model's step count: adopt the active model's own
  if (S.mdef && C.model !== S.mdef.id) { C.steps = S.mdef.steps; C.guidance = S.mdef.guidance; C.scheduler = S.mdef.scheduler; C.model = S.mdef.id; }
  C.quality = { ...QDEFAULT(), ...(C.quality || {}) };
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(C)); } catch { /* private mode */ } };

  const mine = new Set();           // job ids started from this view
  let session = [];                 // image records shown in the strip
  let selected = null;
  let pending = [];                 // placeholder tiles while generating
  let avgMs = 300;
  const els = {};

  // ---------------------------------------------------------- prompt
  const ta = h('textarea', { placeholder: 'Describe what you want to see…  Use (word:1.3) to emphasise, [word] to soften, {red|blue|gold} for random choices.', value: C.prompt, spellcheck: false });
  const tok = h('span', { class: 'tok' }, '');
  const countTok = tokenCounter(() => finalPrompt(), tok);
  const final = h('div', { class: 'preview-prompt' });
  const refreshFinal = () => { final.textContent = finalPrompt(); countTok(); };
  const finalPrompt = () => [C.prompt.trim().replace(/,\s*$/, ''), ...styleText(C.styles).map((s) => (Math.abs(s.weight - 1) < .01 ? s.text : `(${s.text}:${s.weight.toFixed(2)})`))].filter(Boolean).join(', ');
  ta.addEventListener('input', () => { C.prompt = ta.value; save(); refreshFinal(); });

  const assistBtn = h('button', { class: 'btn sm ghost', title: 'Rewrite your idea as a rich SD-Turbo prompt with the local language model', onclick: async (e) => {
    if (!S.status.llm.available) return toast('Local language model not found', 'err');
    const b = e.currentTarget; b.disabled = true; b.lastChild.textContent = 'Thinking…';
    try { const r = await api('/api/assist', { method: 'POST', body: { text: C.prompt, mode: 'expand' } }); ta.value = C.prompt = r.text.replace(/^["']|["']$/g, ''); save(); refreshFinal(); }
    catch (err) { toast(err.message, 'err'); }
    b.disabled = false; b.lastChild.textContent = 'Enhance';
  } }, icon('sparkles'), 'Enhance');
  const promptBox = h('div', { class: 'promptbox' }, ta,
    h('div', { class: 'tools' },
      h('button', { class: 'btn sm ghost', onclick: () => { ta.value = C.prompt = S.lib.examples[Math.floor(Math.random() * S.lib.examples.length)]; save(); refreshFinal(); } }, icon('dice'), 'Example'),
      assistBtn, h('span', { class: 'grow' }), tok));

  // ---------------------------------------------------------- styles
  const sb = styleBrowser(C.styles, () => { save(); refreshFinal(); stylesAcc.sum(`${C.styles.length} active`); });
  const stylesAcc = accordion('Styles & modifiers', 'layers',
    [sb, h('div', { class: 'row' }, h('button', { class: 'btn sm', onclick: () => { C.styles.length = 0; const pool = S.lib.styles; for (let i = 0; i < 3; i++) { const s = pool[Math.floor(Math.random() * pool.length)]; if (!C.styles.some((a) => a.id === s.id)) C.styles.push({ id: s.id, weight: 1 }); } sb.redraw(); save(); refreshFinal(); stylesAcc.sum(`${C.styles.length} active`); } }, icon('dice'), 'Random mix'),
      h('button', { class: 'btn sm', onclick: () => { C.styles.length = 0; sb.redraw(); save(); refreshFinal(); stylesAcc.sum('0 active'); } }, 'Clear')),
      h('div', { class: 'hint' }, 'Hover a chip to see its text. Weights below 1 soften a style, above 1 push it harder. Order matters — earlier terms get more attention.')],
    true, `${C.styles.length} active`);

  // ---------------------------------------------------------- sampling
  const stepsS = slider({ tip: 'Denoising passes. SD-Turbo is distilled to need only 1–4; 2 is the sweet spot.', label: 'Steps', min: 1, max: 8, value: C.steps, onInput: (v) => { C.steps = v; save(); upd(); }, hint: 'SD-Turbo is distilled for 1–4 steps. 2 is the sweet spot; beyond 4 rarely helps.' });
  const guideS = slider({ tip: 'How hard the model follows the prompt. 0 is native for SD-Turbo; negative prompts only apply above 1.', label: 'Guidance (CFG)', min: 0, max: 3, step: .1, value: C.guidance, fmt: (v) => v.toFixed(1), onInput: (v) => { C.guidance = v; save(); upd(); } });
  const guideHint = h('div', { class: 'hint' });
  const sched = h('select', { onchange: () => { C.scheduler = sched.value; save(); } }, Object.entries(S.lib.schedulers).map(([k, v]) => h('option', { value: k, selected: k === C.scheduler }, v)));
  const neg = h('textarea', { style: { minHeight: '54px' }, value: C.negative, oninput: () => { C.negative = neg.value; save(); } });
  const negField = field('Negative prompt', neg);
  const clipSeg = seg([[1, 'CLIP 1'], [2, 'CLIP 2'], [3, 'CLIP 3']], C.clip_skip, (v) => { C.clip_skip = v; save(); });
  const sampAcc = accordion('Sampling', 'sliders', [
    stepsS, guideS, guideHint, field('Sampler', sched), field('Text encoder depth (clip skip)', clipSeg, 'Higher values read the prompt more loosely and often look more painterly.'), negField,
  ], true, '');

  // ---------------------------------------------------------- size / hires
  const wS = slider({ label: 'Width', min: 256, max: 768, step: 64, value: C.width, fmt: (v) => `${v}px`, onInput: (v) => { C.width = v; save(); upd(); markSize(); } });
  const hS = slider({ label: 'Height', min: 256, max: 768, step: 64, value: C.height, fmt: (v) => `${v}px`, onInput: (v) => { C.height = v; save(); upd(); markSize(); } });
  const sizeChips = h('div', { class: 'chips' });
  const markSize = () => { clear(sizeChips); SIZES.forEach(([n, w, hh]) => sizeChips.append(h('span', { class: `chip ${C.width === w && C.height === hh ? 'on' : ''}`, onclick: () => { C.width = w; C.height = hh; wS.set(w); hS.set(hh); save(); markSize(); upd(); } }, `${n} ${w}×${hh}`))); sizeAcc && sizeAcc.sum(`${C.width}×${C.height}`); };
  const hrOn = toggle('Hires fix', C.hires.enabled, (v) => { C.hires.enabled = v; save(); upd(); }, 'Upscale then refine with img2img for crisper detail. Slower and uses more VRAM.');
  const hrScale = slider({ label: 'Hires scale', min: 1.25, max: 2, step: .25, value: C.hires.scale, fmt: (v) => `×${v}`, onInput: (v) => { C.hires.scale = v; save(); upd(); } });
  const hrStr = slider({ label: 'Refine strength', min: .2, max: .8, step: .05, value: C.hires.strength, fmt: (v) => v.toFixed(2), onInput: (v) => { C.hires.strength = v; save(); } });
  const sizeAcc = accordion('Size & hires', 'expand', [sizeChips, wS, hS, hrOn, hrScale, hrStr,
    h('div', { class: 'hint' }, 'Native resolution is 512px. Other sizes work but extreme aspect ratios can duplicate subjects.')], false, '');
  markSize();

  // ---------------------------------------------------------- seed
  const seedIn = h('input', { type: 'text', placeholder: 'blank = random', value: C.seed, oninput: () => { C.seed = seedIn.value.replace(/\D/g, ''); save(); } });
  const seedSeg = seg([['random', 'Random'], ['fixed', 'Fixed'], ['increment', 'Increment']], C.seed_mode, (v) => { C.seed_mode = v; save(); upd(); });
  const seedAcc = accordion('Seed', 'dice', [seedSeg,
    h('div', { class: 'row' }, seedIn, h('button', { class: 'btn icon', title: 'Roll a seed', onclick: () => { seedIn.value = C.seed = String(Math.floor(Math.random() * 2 ** 31)); save(); } }, icon('dice'))),
    h('div', { class: 'hint' }, 'Fixed: every image uses the seed — change only the prompt to explore variations of one composition. Increment: seed, seed+1, seed+2…')], false, C.seed_mode);

  // ---------------------------------------------------------- batch
  const countS = slider({ label: 'Images', min: 1, max: 64, value: C.count, onInput: (v) => { C.count = v; save(); upd(); } });
  const matrixT = toggle('Prompt matrix', C.matrix, (v) => { C.matrix = v; save(); upd(); }, 'Expand every {a|b|c} group into all combinations (images per combination = the count above) instead of picking randomly.');
  const batchAcc = accordion('Batch', 'grid', [countS, matrixT, h('div', { class: 'hint', id: 'batchinfo' })], true, '');

  // ---------------------------------------------------------- img2img
  const dz = h('div', { class: 'dropzone' });
  const strS = slider({ label: 'Denoise strength', min: .1, max: 1, step: .05, value: C.strength, fmt: (v) => v.toFixed(2), onInput: (v) => { C.strength = v; save(); upd(); } });
  const strHint = h('div', { class: 'hint' });
  const fileIn = h('input', { type: 'file', accept: 'image/*', style: { display: 'none' }, onchange: () => fileIn.files[0] && upload(fileIn.files[0]) });
  const drawDz = () => {
    clear(dz);
    if (C.init) dz.append(h('img', { src: C.init.url }), h('button', { class: 'btn icon sm x', onclick: (e) => { e.stopPropagation(); C.init = null; save(); drawDz(); upd(); } }, icon('x')));
    else dz.append(icon('upload'), h('div', {}, 'Drop, paste or click to add an image'), h('div', { class: 'tiny' }, 'or press “Img2img” on any result'));
    imgAcc.sum(C.init ? 'active' : 'off');
  };
  async function upload(file) {
    const fd = new FormData(); fd.append('file', file);
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    if (!r.ok) return toast('Upload failed', 'err');
    const j = await r.json();
    C.init = { upload_id: j.upload_id, url: j.url }; save(); drawDz(); upd(); imgAcc.classList.add('open');
  }
  dz.addEventListener('click', () => fileIn.click());
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('over'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('over'));
  dz.addEventListener('drop', (e) => { e.preventDefault(); dz.classList.remove('over'); e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]); });
  window.addEventListener('paste', (e) => { const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith('image/')); if (f && root.classList.contains('active')) upload(f); });
  const imgAcc = accordion('Image to image', 'image', [dz, fileIn, strS, strHint], false, 'off');
  drawDz();

  // ---------------------------------------------------------- quality loop + global auto-fix settings
  const qc = qualityControls(C.quality, () => { save(); qualAcc.sum(C.quality.enabled ? 'on' : 'off'); upd(); });
  // Set-and-forget defaults live on the server (library/settings.json), shared with the MCP tools:
  // these toggles edit them directly, and generations omit per-call values so the settings decide.
  const G = { auto_fix_faces: true, face_strength: 0.5, auto_fix_hands: true, hand_strength: 0.5 };
  const putSetting = (k, v) => { G[k] = v; api('/api/settings', { method: 'POST', body: { [k]: v } }).catch((e) => toast(e.message, 'err')); };
  const faceT = toggle('Auto-fix faces', G.auto_fix_faces, (v) => putSetting('auto_fix_faces', v), 'Set and forget: after every generation, small faces (20-40 px in full-body and group shots, which looks like wax) are re-rendered at full resolution. No vision model needed. Skipped on 1-step models, where it would smear.');
  const faceStr = slider({ label: 'Face fix strength', min: .3, max: .8, step: .05, value: G.face_strength, fmt: (v) => v.toFixed(2), onInput: (v) => putSetting('face_strength', v), hint: 'Low keeps the original face, high redraws it.' });
  const handT = toggle('Auto-fix hands', G.auto_fix_hands, (v) => putSetting('auto_fix_hands', v), 'Set and forget: hands are re-rendered after every generation when a vision model can locate them; without one this is skipped with a note. Skipped on 1-step models.');
  const handStr = slider({ label: 'Hand fix strength', min: .3, max: .62, step: .02, value: G.hand_strength, fmt: (v) => v.toFixed(2), onInput: (v) => putSetting('hand_strength', v), hint: 'Higher redraws more; too high hallucinates extra fingers.' });
  api('/api/settings').then((r) => {
    Object.assign(G, r.settings || {});
    faceT.set(G.auto_fix_faces); faceStr.set(G.face_strength); handT.set(G.auto_fix_hands); handStr.set(G.hand_strength);
  }).catch(() => { /* defaults shown; server unreachable */ });
  const qualAcc = accordion('Quality loop', 'sparkles', [faceT, faceStr, handT, handStr, qc], false, C.quality.enabled ? 'on' : 'off');

  // ---------------------------------------------------------- presets
  const presetName = h('input', { type: 'text', placeholder: 'Preset name' });
  const presetList = h('div', { class: 'chips' });
  const drawPresets = () => {
    clear(presetList);
    Object.keys(S.lib.presets).forEach((n) => presetList.append(h('span', { class: 'chip', title: 'Click to load · right-click to delete', onclick: () => { applyPreset(S.lib.presets[n]); toast(`Loaded “${n}”`); }, oncontextmenu: async (e) => { e.preventDefault(); if (confirm(`Delete preset “${n}”?`)) { S.lib.presets = await api(`/api/presets/${encodeURIComponent(n)}`, { method: 'DELETE' }); drawPresets(); } } }, n)));
    if (!presetList.children.length) presetList.append(h('span', { class: 'tiny' }, 'No presets yet.'));
  };
  const snapshot = () => { const { init, ...rest } = C; return JSON.parse(JSON.stringify(rest)); };
  const applyPreset = (p) => { C = { ...C, ...JSON.parse(JSON.stringify(p)) }; save(); rebuild(); };
  const presetAcc = accordion('Presets', 'save', [h('div', { class: 'row' }, presetName, h('button', { class: 'btn', onclick: async () => { const n = presetName.value.trim(); if (!n) return; S.lib.presets = await api(`/api/presets/${encodeURIComponent(n)}`, { method: 'PUT', body: snapshot() }); presetName.value = ''; drawPresets(); toast('Preset saved'); } }, 'Save')), presetList,
    h('div', { class: 'hint' }, 'Presets capture prompt, styles and all settings (not the init image).')], false, '');
  drawPresets();

  // ---------------------------------------------------------- dock
  const genBtn = h('button', { class: 'btn primary big', onclick: () => generate() }, icon('zap'), h('span', {}, 'Generate'), h('kbd', { style: { marginLeft: 6, background: 'rgba(0,0,0,.25)', color: '#fff', border: 0 } }, 'Ctrl ↵'));
  const stopBtn = h('button', { class: 'btn big danger', style: { display: 'none' }, onclick: () => api('/api/jobs/cancel-all', { method: 'POST' }) }, icon('stop'), 'Stop');
  const dock = h('div', { class: 'dock' }, h('div', { class: 'row' }, genBtn, stopBtn));

  addTip(stylesAcc, 'Pick a medium, lighting, camera or mood. Each active style has a weight; earlier terms get more attention.');
  addTip(qualAcc, 'A vision model finds faces and hands and re-renders them at full resolution. Optional acceptance criteria let you define what counts as fixed.');
  addTip(sampAcc, 'Leave these alone unless experimenting: SD-Turbo works best at 2 steps, guidance 0.');
  addTip(sizeAcc, 'Native size is 512 px. Hires fix re-renders an upscaled copy for crisper detail. For big sizes use Edit › Upscale.');
  addTip(batchAcc, 'Render many at once. Prompt matrix expands every {a|b} group into all combinations.');
  addTip(imgAcc, 'Start from an image instead of noise. Lower strength stays close to it; higher reimagines it.');
  addTip(seedAcc, 'The seed fixes the starting noise. Fixed seed + new prompt keeps the composition.');
  addTip(presetAcc, 'Save and recall your whole setup. Right-click a preset to delete it.');
  const scroll = h('div', { class: 'scroll' });
  const controls = h('div', { class: 'controls' }, scroll, dock);
  const build = () => { clear(scroll); scroll.append(h('div', { class: 'stack' }, promptBox, final, stylesAcc, qualAcc, sampAcc, sizeAcc, batchAcc, imgAcc, seedAcc, presetAcc)); };
  build();

  function upd() {
    const cfg = C.guidance > 1;
    negField.style.opacity = cfg ? 1 : .4;
    guideHint.className = `hint ${C.guidance > 0 && C.guidance <= 1 ? 'warn' : ''}`;
    guideHint.innerHTML = C.guidance === 0 ? '<b>0 = how SD-Turbo was trained.</b> Negative prompts are ignored at this setting.'
      : C.guidance <= 1 ? 'Values between 0 and 1 have no effect — use 0 or go above 1.'
      : 'CFG on: negative prompt active, ~2× slower. Keep ≤ 1.5 or colours burn out.';
    sampAcc.sum(`${C.steps} steps · cfg ${C.guidance.toFixed(1)}`);
    batchAcc.sum(`${C.count}`);
    const eff = Math.max(1, Math.floor(C.steps * C.strength + 1e-6));
    strHint.textContent = C.steps * C.strength < 1 ? `Steps will be raised to ${Math.ceil(1 / C.strength)} so at least one denoising step runs.` : `Runs ${eff} denoising step${eff > 1 ? 's' : ''}. Low = stays close to the source, high = reimagines it.`;
    const qExtra = C.quality.enabled ? (C.quality.verify === 'vision' ? 60000 : 14000) + (C.quality.best_of - 1) * 12000 : 0;
    const per = qExtra + (C.guidance > 1 ? 2 : 1) * avgMs * (C.hires.enabled ? 2.6 : 1) * (C.width * C.height) / (512 * 512);
    const n = C.matrix ? Math.max(1, (C.prompt.match(/\{[^{}]+\}/g) || []).reduce((a, g) => a * g.slice(1, -1).split('|').length, 1)) * C.count : C.count;
    const bi = document.getElementById('batchinfo');
    if (bi) bi.textContent = `${n} image${n > 1 ? 's' : ''} · about ${Math.max(1, Math.round(n * per / 1000))} s`;
  }

  function rebuild() {
    ta.value = C.prompt; stepsS.set(C.steps); guideS.set(C.guidance); sched.value = C.scheduler; neg.value = C.negative;
    clipSeg.set(C.clip_skip); wS.set(C.width); hS.set(C.height); hrOn.set(C.hires.enabled); hrScale.set(C.hires.scale); hrStr.set(C.hires.strength);
    qc.redraw(); qualAcc.sum(C.quality.enabled ? 'on' : 'off'); seedSeg.set(C.seed_mode); seedIn.value = C.seed; countS.set(C.count); strS.set(C.strength); matrixT.set(C.matrix);
    sb.redraw(); markSize(); drawDz(); refreshFinal(); upd(); stylesAcc.sum(`${C.styles.length} active`); seedAcc.sum(C.seed_mode);
  }

  // ---------------------------------------------------------- generate
  const spec = () => ({
    prompt: C.prompt, styles: styleText(C.styles), negative: C.negative, width: C.width, height: C.height, steps: C.steps,
    guidance: C.guidance, scheduler: C.scheduler, clip_skip: C.clip_skip, seed_mode: C.seed_mode, seed: C.seed ? +C.seed : null,
    count: C.count, matrix: C.matrix, init: C.init ? (C.init.image_id ? { image_id: C.init.image_id } : { upload_id: C.init.upload_id }) : null,
    strength: C.strength, hires: C.hires, quality: C.quality,
    // no face_detail/repair_hands here: absent means the global auto-fix settings decide
  });
  async function generate() {
    if (!C.prompt.trim()) return toast('Write a prompt first', 'err');
    if (S.status.engine.state === 'error') return toast(S.status.engine.message, 'err');
    try {
      const j = await api('/api/generate', { method: 'POST', body: spec() });
      mine.add(j.id);
      const n = Math.min(C.matrix ? 24 : C.count, 24);
      for (let i = 0; i < n; i++) pending.push(h('div', { class: 'tile t pending' }));
      drawStrip(); setBusy(true);
    } catch (e) { toast(e.message, 'err'); }
  }

  // ---------------------------------------------------------- stage
  const canvas = h('div', { class: 'canvas' });
  const genbar = h('div', { class: 'genbar' }, h('b'));
  const strip = h('div', { class: 'strip' });
  const stage = h('div', { class: 'stage' }, canvas, strip);

  const drawEmpty = () => canvas.append(h('div', { class: 'empty' },
    h('div', { class: 'orb' }, icon('sparkles')), h('h2', {}, 'Your canvas is ready'),
    h('div', {}, 'Write a prompt, pick a few styles and hit Generate. SD-Turbo makes an image in a fraction of a second.'),
    h('div', { class: 'facts' },
      h('div', {}, h('b', {}, '1–4 steps'), ' is all this model needs — it is distilled for speed.'),
      h('div', {}, h('b', {}, 'Guidance 0'), ' is native; negative prompts only apply above 1.'),
      h('div', {}, h('b', {}, 'Same seed, new prompt'), ' keeps composition — great for variations.'),
      h('div', {}, h('b', {}, 'Storyboard'), ' turns a scene into a sequence with smooth transitions.'))));

  const drawCanvas = () => {
    clear(canvas); canvas.append(genbar);
    const r = selected;
    if (!r) return drawEmpty();
    canvas.append(h('img', { class: 'shot', src: fileUrl(r), onclick: () => openLightbox(session.slice(), session.indexOf(r), lbCtx) }));
    canvas.append(h('div', { class: 'actions' },
      h('button', { class: `btn icon ${r.fav ? 'on' : ''}`, title: 'Favorite', onclick: async (e) => { r.fav = !r.fav; await api(`/api/images/${r.id}`, { method: 'PATCH', body: { fav: r.fav } }); e.currentTarget.classList.toggle('on', r.fav); } }, icon('star')),
      h('button', { class: 'btn icon', title: 'Use as img2img source', onclick: () => actions.img2img(r) }, icon('wand')),
      h('button', { class: 'btn icon', title: 'Edit: paint, extend, upscale, grade', onclick: () => actions.edit(r) }, icon('edit')),
      h('button', { class: 'btn icon', title: 'Repair faces & hands', onclick: () => actions.refine([r.id]) }, icon('sparkles')),
      h('button', { class: 'btn icon', title: 'Reuse settings', onclick: () => actions.reuse(r) }, icon('refresh')),
      h('button', { class: 'btn icon', title: 'Copy prompt', onclick: () => copy(r.prompt) }, icon('copy')),
      h('a', { class: 'btn icon', title: 'Download', href: fileUrl(r), download: r.file }, icon('download'))));
    canvas.append(h('div', { class: 'meta' }, h('span', { class: 'badge' }, `${r.w}×${r.h}`), h('span', { class: 'badge' }, `seed ${r.seed}`), h('span', { class: 'badge' }, `${r.gen_ms} ms`), h('span', { class: 'badge' }, `${r.params.steps} steps`), r.params.refine && r.params.refine.fixed ? h('span', { class: 'badge fixed' }, `✦ ${r.params.refine.fixed} repaired`) : null));
  };
  const lbCtx = { onDelete: (r) => { session = session.filter((x) => x.id !== r.id); if (selected && selected.id === r.id) selected = session[0] || null; drawStrip(); drawCanvas(); } };
  const drawStrip = () => {
    clear(strip);
    pending.forEach((p) => strip.append(p));
    session.forEach((r) => strip.append(h('div', { class: `t ${selected && selected.id === r.id ? 'sel' : ''}`, onclick: () => { selected = r; drawStrip(); drawCanvas(); } }, h('img', { src: thumbUrl(r.id), loading: 'lazy' }))));
  };
  const setBusy = (b) => { genBtn.style.display = b ? 'none' : ''; stopBtn.style.display = b ? '' : 'none'; genbar.classList.toggle('on', b); if (!b) genbar.firstChild.style.width = '0'; };
  const busyJob = () => Object.values(S.jobs).find((j) => mine.has(j.id) && (j.state === 'running' || j.state === 'queued'));

  bus.on('image', (ev) => {
    if (!mine.has(ev.job_id)) return;
    const r = ev.image;
    pending.shift();
    session.unshift(r); selected = r;
    avgMs = avgMs * .6 + (r.gen_ms || avgMs) * .4;
    drawStrip(); drawCanvas();
    bar();
  });
  const bar = (stepFrac = 0) => {
    const j = busyJob(); if (!j || !j.total) return;
    genbar.classList.add('on');
    genbar.firstChild.style.width = `${clamp(((j.done + stepFrac) / j.total) * 100, 2, 100)}%`;
  };
  bus.on('step', (ev) => { if (mine.has(ev.job_id)) bar(ev.step / ev.steps); });
  bus.on('model', (ev) => { const m = ev.model; C.model = m.id; C.steps = m.steps; C.guidance = m.guidance; C.scheduler = m.scheduler; stepsS.set(C.steps); guideS.set(C.guidance); sched.value = C.scheduler; save(); upd(); });
  bus.on('job', (ev) => {
    if (!mine.has(ev.job.id)) return;
    if (['done', 'error', 'cancelled'].includes(ev.job.state)) {
      pending = []; drawStrip();
      if (!busyJob()) setBusy(false);
      if (ev.job.state === 'error') toast(ev.job.error || 'Generation failed', 'err');
    } else { setBusy(true); bar(); }
  });

  // ---------------------------------------------------------- external actions
  actions.reuse = (r) => {
    const p = r.params || {};
    C.prompt = p.base_prompt || r.prompt;
    C.styles = [];
    (p.styles || []).forEach((s) => { const m = S.lib.styles.find((x) => x.text === s.text); if (m) C.styles.push({ id: m.id, weight: s.weight || 1 }); });
    Object.assign(C, { negative: r.negative || C.negative, width: p.width || r.w, height: p.height || r.h, steps: p.steps ?? 2, guidance: p.guidance ?? 0, scheduler: p.scheduler || 'euler_a', clip_skip: p.clip_skip || 1, seed_mode: 'fixed', seed: String(r.seed), count: 1, hires: p.hires || C.hires });
    save(); rebuild(); actions.goto('create'); toast('Settings restored — seed locked');
  };
  actions.getQuality = () => ({ ...C.quality, enabled: true });
  actions.refine = async (ids) => {
    try {
      const j = await api('/api/refine', { method: 'POST', body: { ids, quality: C.quality } });
      mine.add(j.id); pending.push(h('div', { class: 'tile t pending' })); drawStrip(); setBusy(true); toast('Repairing — this uses the vision model');
    } catch (e) { toast(e.message, 'err'); }
  };
  actions.img2img = (r) => {
    C.init = { image_id: r.id, url: thumbUrl(r.id) }; C.width = Math.min(768, Math.max(256, Math.round(r.w / 64) * 64)); C.height = Math.min(768, Math.max(256, Math.round(r.h / 64) * 64));
    wS.set(C.width); hS.set(C.height); markSize(); save(); drawDz(); upd(); imgAcc.classList.add('open'); actions.goto('create'); toast('Image set as source — adjust strength and generate');
  };

  root.append(controls, stage);
  drawCanvas(); drawStrip(); refreshFinal(); upd();
  // show latest from library
  api('/api/images?kind=image&limit=14').then((r) => { session = r.items; selected = session[0] || null; drawStrip(); drawCanvas(); });
  return { generate, active: () => root.classList.contains('active') };
}
