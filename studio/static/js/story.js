import {
  S, h, icon, api, bus, clear, clamp, toast, field, slider, seg, toggle, accordion, styleBrowser, styleText,
  thumbUrl, openLightbox, modal, qualityControls, QDEFAULT, addTip, actions,
} from './core.js';

const DEFAULT_SCENE = 'A young lighthouse keeper in a yellow raincoat carrying a red lantern, stormy sea, her last night before the lighthouse goes automatic';
const newSettings = () => ({
  width: 576, height: 448, steps: (S.mdef && S.mdef.steps) || 4, guidance: (S.mdef && S.mdef.guidance) || 0, scheduler: (S.mdef && S.mdef.scheduler) || 'euler_a', clip_skip: 1, styles: [{ id: 'painterly', weight: 1 }, { id: 'volumetric', weight: 1 }],
  quality: QDEFAULT(), continuity: true, cast_strength: 1, prev_strength: 0.35, trans_ref: 1,
  kf_mode: 'chained', kf_strength: 0.65, chain_ref: 'prev', seed_mode: 'random', seed: '',
  trans_frames: 8, trans_method: 'flow', trans_effect: 'fade', motion: 'alternate', motion_amount: 0.08, smooth: 2, export_scale: 2, face_detail: true, face_strength: 0.5, trans_strength: 0.35, ease: 'in_out',
  trans_video: true, trans_video_strength: 0.35, trans_morph_strength: 0.75, alive_strength: 0.65, alive_prompt: 'gentle natural motion, wind in hair and clothes, drifting light, cinematic',
  fps: 12, hold_ms: 700, loop: 'loop', sheet_layout: 'comic', sheet_cols: 3, sheet_cell: 384, sheet_gutter: 16, sheet_border: 0, sheet_radius: 0,
});
const newProject = () => ({ name: 'Untitled storyboard', data: { scene: DEFAULT_SCENE, anchor: '', arc: 'cinematic', n: 6, cast: [], shots: [], trans: {}, outputs: null, settings: newSettings() } });

export function initStory(root) {
  let P = null;                     // {id,name,data}
  let projects = [];
  const mine = new Set();
  let saveT = null;
  let running = false;
  let busyShot = -1;
  const el = {};

  // ---------------------------------------------------------- persistence
  const jobRunning = () => Object.values(S.jobs).some((j) => mine.has(j.id) && ['queued', 'running'].includes(j.state));
  const scheduleSave = () => { clearTimeout(saveT); saveT = setTimeout(saveNow, 700); };
  async function saveNow() {
    clearTimeout(saveT);
    if (!P || jobRunning()) return;     // the running job owns the record; we re-save when it finishes
    const r = await api('/api/projects', { method: 'PUT', body: { id: P.id, name: P.name, data: P.data } });
    P.id = r.id;
    const i = projects.findIndex((p) => p.id === r.id);
    if (i < 0) { projects.unshift({ id: r.id, name: r.name }); drawProjects(); }
  }
  const touch = () => { scheduleSave(); };

  async function loadProjects(selectId) {
    projects = await api('/api/projects');
    if (!projects.length) { P = newProject(); await saveNow(); projects = await api('/api/projects'); }
    else if (selectId || !P) P = await api(`/api/projects/${selectId || projects[0].id}`);
    normalize();
    rebuild();
  }

  function normalize() {
    const d = P.data;
    d.settings = { ...newSettings(), ...d.settings };
    d.settings.quality = { ...QDEFAULT(), ...(d.settings.quality || {}) };
    d.trans ||= {}; d.cast ||= [];
    d.shots.forEach((sh) => { sh.cast ||= []; });
  }

  // ---------------------------------------------------------- board (right)
  const projSel = h('select', { style: { width: '210px' }, onchange: async () => { await saveNow(); P = await api(`/api/projects/${projSel.value}`); normalize(); rebuild(); } });
  const nameIn = h('input', { class: 'pname', type: 'text', onchange: () => { P.name = nameIn.value || 'Untitled storyboard'; touch(); drawProjects(); } });
  const drawProjects = () => { clear(projSel); projects.forEach((p) => projSel.append(h('option', { value: p.id, selected: !!P && p.id === P.id }, P && p.id === P.id ? P.name : p.name))); };
  const shotsBox = h('div', { class: 'shots' });
  const outBox = h('div', { class: 'outputs' });
  const exportHead = h('div', { class: 'sectionh' }, 'Exports');
  const empty = h('div', { class: 'empty', style: { margin: '90px auto' } }, h('div', { class: 'orb' }, icon('film')), h('h2', {}, 'Plan your first storyboard'),
    h('div', {}, 'Describe a scene on the left and press “Plan shots”. A local language model writes a story bible — cast, props, setting — and one framed prompt per shot, all editable.'),
    h('div', { class: 'facts' }, h('div', {}, h('b', {}, 'Keyframes'), ' use each element’s canonical look as a reference at every denoising step, so characters and props stay recognisable.'),
      h('div', {}, h('b', {}, 'Transitions'), ' track the camera move between shots and build each in-between frame from it (or morph, blend or use an effect), while still referencing both keyframes and the cast.'),
      h('div', {}, h('b', {}, 'Exports'), ' — GIF, MP4, a comic-style sheet and a filmstrip — land in your gallery.')));
  const board = h('div', { class: 'board' },
    h('div', { class: 'boardbar' }, projSel, nameIn, h('span', { style: { flex: 1 } }),
      h('button', { class: 'btn', onclick: () => newProj() }, icon('plus'), 'New'),
      h('button', { class: 'btn', onclick: () => playModal() }, icon('play'), 'Preview'),
      h('button', { class: 'btn', onclick: () => reExport() }, icon('film'), 'Re-export'),
      h('button', { class: 'btn danger icon', title: 'Delete storyboard', onclick: delProj }, icon('trash'))),
    h('div', { class: 'boardscroll' }, shotsBox, exportHead, outBox));

  async function newProj() {
    await saveNow(); P = newProject(); await saveNow(); projects = await api('/api/projects'); rebuild(); toast('New storyboard');
  }
  async function delProj() {
    if (!confirm(`Delete storyboard “${P.name}”? Its generated images stay in the gallery.`)) return;
    await api(`/api/projects/${P.id}`, { method: 'DELETE' }); P = null; await loadProjects();
  }

  const shotCount = () => P.data.shots.length;
  let tokEls = [], tokT;
  const refreshTokens = () => {
    clearTimeout(tokT);
    tokT = setTimeout(async () => {
      try {
        const r = await api('/api/stitch/prompts', { method: 'POST', body: { data: P.data } });
        r.forEach((x, i) => {
          const t = tokEls[i]; if (!t) return;
          t.textContent = `${x.tokens}/75 tok`; t.classList.toggle('warn', x.tokens > 75);
          t.title = (x.tokens > 75 ? 'Over 75 tokens — the end is ignored. Shorten the shot, cast descriptions or styles.\n\n' : 'Final prompt:\n') + x.prompt;
        });
      } catch { /* engine busy */ }
    }, 250);
  };
  let drawCastFn = () => {};

  function motionPick(s) {
    const sel = h('select', { class: 'rulesel', title: 'Camera move while this shot holds', onchange: () => { s.motion = sel.value || null; touch(); } },
      h('option', { value: '' }, 'Camera: default'), Object.entries(S.lib.motions).map(([k, v]) => h('option', { value: k, selected: s.motion === k }, v)));
    return sel;
  }

  function pairModal(i) {
    const d = P.data;
    const ov = (d.pair_overrides ||= {});
    const cur = { method: '', frames: d.settings.trans_frames, effect: d.settings.trans_effect, ...(ov[i] || {}) };
    const body = h('div', { class: 'stack' });
    const draw = () => {
      clear(body);
      body.append(
        field('Style for this transition', seg([['', 'Default'], ['flow', 'Camera + flow'], ['morph', 'Morph'], ['blend', 'Blend'], ['effect', 'Effect']], cur.method || '', (v) => { cur.method = v; draw(); })),
        slider({ label: 'Frames', min: 0, max: 24, value: cur.frames, onInput: (v) => { cur.frames = v; }, hint: '0 makes this a hard cut.' }));
      if ((cur.method || d.settings.trans_method) === 'effect') {
        const sel = h('select', { onchange: () => { cur.effect = sel.value; } }, Object.entries(S.lib.effects).map(([k, v]) => h('option', { value: k, selected: k === cur.effect }, v)));
        body.append(field('Effect', sel));
      }
    };
    draw();
    const m = modal(h('div', {}, h('h2', {}, `Transition ${i + 1} → ${i + 2}`), body, h('div', { class: 'foot' },
      h('button', { class: 'btn', onclick: () => { delete ov[i]; touch(); m.close(); drawShots(); } }, 'Reset to default'),
      h('button', { class: 'btn primary', onclick: () => { ov[i] = { ...(cur.method ? { method: cur.method } : {}), frames: cur.frames, effect: cur.effect }; touch(); m.close(); drawShots(); toast('Saved — run “Transitions only” to apply'); } }, 'Save'))));
  }

  function castChips(s) {
    const d = P.data;
    if (!d.cast.length) return null;
    return h('div', { class: 'chips cast-chips' }, d.cast.map((c) => h('span', {
      class: `chip ${(s.cast || []).includes(c.id) ? 'on' : ''}`, title: `${c.kind}: ${c.desc || '(no description yet)'}`,
      onclick: () => { s.cast ||= []; const k = s.cast.indexOf(c.id); if (k >= 0) s.cast.splice(k, 1); else s.cast.push(c.id); touch(); drawShots(); },
    }, c.name)));
  }

  function drawShots() {
    clear(shotsBox);
    const d = P.data, n = shotCount();
    if (!n) { shotsBox.append(empty); exportHead.style.display = 'none'; clear(outBox); return; }
    exportHead.style.display = '';
    tokEls = [];
    d.shots.forEach((s, i) => {
      const tok = h('span', { class: 'tok' });
      tokEls[i] = tok;
      const pic = h('div', { class: `pic ${busyShot === i ? 'busy' : ''}`, style: { aspectRatio: `${d.settings.width} / ${d.settings.height}` } },
        s.image_id ? h('img', { src: thumbUrl(s.image_id), onclick: () => openLightbox([s.image_id], 0) }) : icon('image'),
        h('div', { class: 'num' }, i + 1),
        h('div', { class: 'ops' },
          h('button', { class: 'btn icon sm', title: 'Re-roll this keyframe (new seed) and its transitions', onclick: () => run('all', [i], true) }, icon('refresh')),
          i > 0 ? h('button', { class: 'btn icon sm', title: 'Move earlier', onclick: () => move(i, -1) }, icon('left')) : null,
          i < n - 1 ? h('button', { class: 'btn icon sm', title: 'Move later', onclick: () => move(i, 1) }, icon('right')) : null,
          h('button', { class: 'btn icon sm danger', title: 'Remove shot', onclick: () => { d.shots.splice(i, 1); d.trans = {}; touch(); drawShots(); } }, icon('x'))));
      const cap = h('input', { type: 'text', value: s.caption || '', placeholder: 'Caption', oninput: () => { s.caption = cap.value; touch(); } });
      const ta = h('textarea', { value: s.prompt, spellcheck: false, oninput: () => { s.prompt = ta.value; touch(); refreshTokens(); } });
      const card = h('div', { class: 'shot', style: { animationDelay: `${i * 40}ms` } }, pic, h('div', { class: 'txt' }, cap, ta, castChips(s), motionPick(s), h('div', { class: 'ft' }, tok, h('span', { class: 'tiny mono' }, s.seed ? `seed ${s.seed}` : ''))));
      const wrap = h('div', { class: 'shotwrap' }, card);
      if (i < n - 1) {
        const ids = d.trans[String(i)] || [];
        const ov = (d.pair_overrides ||= {})[i] || {};
        const m = ov.frames ?? d.settings.trans_frames;
        const frames = h('div', { class: 'frames' });
        if (ids.length) ids.forEach((id) => frames.append(h('img', { src: thumbUrl(id), onclick: () => openLightbox(ids.slice(), ids.indexOf(id)) })));
        else for (let k = 0; k < m; k++) frames.append(h('i'));
        wrap.append(h('div', { class: 'link' }, h('div', { class: 'arrow' }), frames,
          h('div', { class: 'lab' }, m ? `${m} frame${m > 1 ? 's' : ''}${ov.method ? ` · ${ov.method === 'effect' ? S.lib.effects[ov.effect || d.settings.trans_effect] : ov.method}` : ''}` : 'cut'),
          h('button', { class: 'btn sm ghost', title: 'Customise this transition', onclick: () => pairModal(i) }, icon('sliders')),
          m ? h('button', { class: 'btn sm ghost', title: 'Regenerate only this transition', onclick: () => run('transitions', [i], false, true) }, icon('refresh')) : null));
      }
      shotsBox.append(wrap);
    });
    shotsBox.append(h('button', { class: 'addshot', onclick: () => { d.shots.push({ caption: `Shot ${n + 1}`, prompt: 'medium shot, ', seed: null, image_id: null }); touch(); drawShots(); } }, h('div', {}, icon('plus'), h('div', {}, 'Add shot'))));
    drawOutputs();
    refreshTokens();
  }
  function drawOutputs() {
    clear(outBox);
    const o = P.data.outputs;
    if (!o) { outBox.append(h('div', { class: 'tiny' }, 'Run the storyboard to produce a GIF, MP4, storyboard sheet and filmstrip.')); return; }
    [['sheet', 'Storyboard sheet'], ['strip', 'Filmstrip'], ['gif', 'Animated GIF'], ['mp4', 'MP4 video']].forEach(([k, label]) => {
      if (o[k]) outBox.append(h('div', { class: 'out', onclick: () => openLightbox([o[k]], 0) }, h('img', { src: thumbUrl(o[k]) }), h('div', {}, label, h('span', {}, k.toUpperCase()))));
    });
  }
  function move(i, d) {
    const a = P.data.shots; [a[i], a[i + d]] = [a[i + d], a[i]]; P.data.trans = {}; P.data.outputs = null; touch(); drawShots();
  }

  // ---------------------------------------------------------- player
  function sequence() {
    const d = P.data, seq = [];
    d.shots.forEach((s, i) => {
      if (s.image_id) seq.push({ id: s.id || s.image_id, hold: true });
      if (i < d.shots.length - 1) (d.trans[String(i)] || []).forEach((id) => seq.push({ id, hold: false }));
    });
    return seq;
  }
  function playModal() {
    const seq = sequence();
    if (!seq.length) return toast('Generate keyframes first', 'err');
    const cfg = P.data.settings;
    const cv = h('canvas', { width: cfg.width, height: cfg.height });
    const ctx = cv.getContext('2d');
    const imgs = seq.map((s) => { const im = new Image(); im.src = thumbUrl(s.id); return im; });
    let idx = 0, t0 = performance.now(), playing = true, raf = 0, smooth = true, dir = 1;
    const scrub = h('input', { type: 'range', min: 0, max: seq.length - 1, value: 0, oninput: () => { idx = +scrub.value; t0 = performance.now(); } });
    const dur = (i) => (seq[i].hold ? cfg.hold_ms : 1000 / cfg.fps);
    const fit = (im) => { const r = Math.min(cv.width / im.naturalWidth, cv.height / im.naturalHeight); const w = im.naturalWidth * r, hh = im.naturalHeight * r; return [(cv.width - w) / 2, (cv.height - hh) / 2, w, hh]; };
    const tick = (now) => {
      if (!document.body.contains(cv)) return;
      let el = now - t0;
      if (playing && el >= dur(idx)) {
        el = 0; t0 = now;
        if (cfg.loop === 'pingpong') { if (idx + dir >= seq.length || idx + dir < 0) dir *= -1; idx += dir; } else if (idx + 1 >= seq.length) { if (cfg.loop === 'once') { playing = false; playBtn.replaceChildren(icon('play')); } else idx = 0; } else idx++;
        scrub.value = idx;
      }
      const a = imgs[idx], b = imgs[Math.min(idx + 1, seq.length - 1)];
      ctx.fillStyle = '#000'; ctx.fillRect(0, 0, cv.width, cv.height);
      if (a.complete && a.naturalWidth) { ctx.globalAlpha = 1; ctx.drawImage(a, ...fit(a)); }
      if (smooth && playing && !seq[idx].hold && b.complete && b.naturalWidth && idx + 1 < seq.length) { ctx.globalAlpha = clamp(el / dur(idx), 0, 1) * .5; ctx.drawImage(b, ...fit(b)); ctx.globalAlpha = 1; }
      raf = requestAnimationFrame(tick);
    };
    const playBtn = h('button', { class: 'btn icon', onclick: () => { playing = !playing; t0 = performance.now(); playBtn.replaceChildren(icon(playing ? 'pause' : 'play')); } }, icon('pause'));
    const m = modal(h('div', {}, h('h2', {}, `Preview · ${seq.length} frames`), h('div', { class: 'player' }, cv),
      h('div', { class: 'scrub row' }, playBtn, scrub, h('div', { style: { width: 150 } }, toggle('Blend', true, (v) => { smooth = v; })))), true);
    raf = requestAnimationFrame(tick);
    const obs = new MutationObserver(() => { if (!document.body.contains(m)) { cancelAnimationFrame(raf); obs.disconnect(); } });
    obs.observe(document.body, { childList: true });
  }

  // ---------------------------------------------------------- run
  async function run(stage, indices = null, reseed = false, assemble = true, castIds = null) {
    if (!shotCount()) return toast('Plan some shots first', 'err');
    if (S.status.engine.state === 'error') return toast(S.status.engine.message, 'err');
    await saveNow();
    try {
      const j = await api('/api/stitch/run', { method: 'POST', body: { project_id: P.id, stage, indices, cast_ids: castIds, reseed: reseed || (stage === 'all' && !indices && !P.data.shots.some((s) => s.image_id)), assemble } });
      mine.add(j.id); setRunning(true);
    } catch (e) { toast(e.message, 'err'); }
  }
  async function reExport() {
    await saveNow();
    try { await api('/api/stitch/assemble', { method: 'POST', body: { project_id: P.id } }); await patchFromServer(); toast('Exports updated'); } catch (e) { toast(e.message, 'err'); }
  }
  async function patchFromServer() {
    const srv = await api(`/api/projects/${P.id}`);
    const sd = srv.data;
    if (sd.shots.length === P.data.shots.length) sd.shots.forEach((s, i) => { P.data.shots[i].image_id = s.image_id; P.data.shots[i].seed = s.seed; });
    P.data.trans = sd.trans || {}; P.data.outputs = sd.outputs || null; P.data.base_seed = sd.base_seed;
    (sd.cast || []).forEach((sc) => { const lc = P.data.cast.find((x) => x.id === sc.id); if (lc) { lc.ref_image_id = sc.ref_image_id; lc.candidates = sc.candidates || []; } });
    drawCastFn(); drawShots();
  }
  let patchT;
  bus.on('image', (ev) => { if (mine.has(ev.job_id) && ev.image.project === P?.id) { clearTimeout(patchT); patchT = setTimeout(patchFromServer, 250); } });
  bus.on('job', async (ev) => {
    if (!mine.has(ev.job.id)) return;
    const j = ev.job;
    const m = /Keyframe (\d+)\//.exec(j.message || '');
    const nb = m ? +m[1] - 1 : -1;
    if (nb !== busyShot) { busyShot = nb; shotsBox.querySelectorAll('.pic').forEach((p, i) => p.classList.toggle('busy', i === busyShot)); }
    if (['done', 'error', 'cancelled'].includes(j.state)) {
      busyShot = -1; setRunning(false);
      await patchFromServer(); await saveNow();
      if (j.state === 'error') toast(j.error || 'Storyboard failed', 'err');
      else if (j.state === 'done') toast('Storyboard complete');
    }
  });
  function setRunning(b) { running = b; el.go.style.display = b ? 'none' : ''; el.kf.disabled = el.tr.disabled = el.an.disabled = el.cast.disabled = b; el.stop.style.display = b ? '' : 'none'; }

  // ---------------------------------------------------------- controls (left)
  const controls = h('div', { class: 'controls' });
  function rebuild() {
    const d = P.data, st = d.settings;
    nameIn.value = P.name; drawProjects(); projSel.value = P.id;
    const set = (k) => (v) => { st[k] = v; touch(); };
    const scene = h('textarea', { style: { minHeight: '104px', fontSize: '13.5px' }, value: d.scene, placeholder: 'Describe the scene, characters and mood…', oninput: () => { d.scene = scene.value; touch(); } });
    const anchor = h('textarea', { style: { minHeight: '66px' }, value: d.anchor || '', placeholder: 'Recurring location & lighting, added to every shot (filled in by the planner)', oninput: () => { d.anchor = anchor.value; touch(); drawShots(); } });
    const nS = slider({ label: 'Number of shots', min: 2, max: 12, value: d.n || 6, onInput: (v) => { d.n = v; touch(); } });
    const arc = h('select', { onchange: () => { d.arc = arc.value; touch(); } }, Object.entries(S.lib.arcs).map(([k, v]) => h('option', { value: k, selected: k === d.arc }, v)));
    const llmOn = toggle('Write shots with local language model', S.status.llm.available, (v) => (useLLM = v), S.status.llm.available ? 'Qwen2.5-1.5B runs on CPU (~40 s). Off = instant cinematic templates.' : 'No local model found in the Hugging Face cache — using templates.');
    let useLLM = S.status.llm.available;
    const planBtn = h('button', { class: 'btn primary', onclick: async () => {
      if (!d.scene.trim()) return toast('Describe the scene first', 'err');
      if (d.shots.some((s) => s.image_id) && !confirm('Replace the current shots? Generated images stay in your gallery.')) return;
      planBtn.disabled = true; planBtn.lastChild.textContent = useLLM ? 'Planning… (~40 s)' : 'Planning…';
      try {
        const r = await api('/api/stitch/plan', { method: 'POST', body: { scene: d.scene, n: d.n || 6, arc: d.arc, use_llm: useLLM } });
        d.anchor = r.anchor || ''; d.cast = r.cast || []; d.shots = r.shots.map((s) => ({ ...s, seed: null, image_id: null })); d.trans = {}; d.outputs = null;
        if (r.note) toast(r.note, 'err');
        if (!P.name || P.name.startsWith('Untitled')) { P.name = d.scene.split(/[,.]/)[0].slice(0, 40); }
        await saveNow(); rebuild(); toast(d.cast.length ? `Planned ${d.shots.length} shots with ${d.cast.length} cast — review the descriptions, then design looks` : `Planned ${d.shots.length} shots (${r.source})`);
      } catch (e) { toast(e.message, 'err'); }
      planBtn.disabled = false; planBtn.lastChild.textContent = 'Plan shots';
    } }, icon('wand'), h('span', {}, 'Plan shots'));

    const sb = styleBrowser(st.styles, () => { touch(); lookAcc.sum(`${st.styles.length} styles`); drawShots(); });
    const sizeOpts = [[512, 512, '512²'], [576, 448, '4:3'], [640, 384, '16:10'], [768, 384, '2:1'], [448, 576, '3:4']];
    const sizeSeg = seg(sizeOpts.map(([w, hh, l]) => [`${w}x${hh}`, l]), `${st.width}x${st.height}`, (v) => { [st.width, st.height] = v.split('x').map(Number); touch(); });
    const sched = h('select', { onchange: () => { st.scheduler = sched.value; touch(); } }, Object.entries(S.lib.schedulers).map(([k, v]) => h('option', { value: k, selected: k === st.scheduler }, v)));
    const lookAcc = accordion('Look & model', 'layers', [sb, field('Frame size', sizeSeg), slider({ label: 'Steps', min: 1, max: 8, value: st.steps, onInput: set('steps') }), field('Sampler', sched),
      toggle('Face detail pass', st.face_detail !== false, (v) => { st.face_detail = v; touch(); }, 'Re-renders every small face in each keyframe at full resolution (faces are only 20-40 px wide in a medium or full-body shot, which looks like wax). About 10 s per keyframe.'),
      slider({ label: 'Face detail strength', min: .3, max: .8, step: .05, value: st.face_strength || .5, fmt: (v) => v.toFixed(2), onInput: set('face_strength'), hint: 'Low keeps the original face, high redraws it.' })], false, `${st.styles.length} styles`);

    const kfStr = slider({ label: 'Chain strength', min: .3, max: .95, step: .05, value: st.kf_strength, fmt: (v) => v.toFixed(2), onInput: set('kf_strength'), hint: 'Lower keeps more of the reference shot (identity, palette); higher follows the new shot prompt.' });
    const chainRef = seg([['first', 'From shot 1'], ['prev', 'From previous']], st.chain_ref, set('chain_ref'));
    const kfMode = seg([['independent', 'Independent'], ['shared', 'Shared seed'], ['chained', 'Chained']], st.kf_mode, (v) => { st.kf_mode = v; touch(); vis(); });
    const kfHint = h('div', { class: 'hint' });
    const seedMode = seg([['random', 'Random seed'], ['fixed', 'Fixed seed']], st.seed_mode, set('seed_mode'));
    const seedIn = h('input', { type: 'text', value: st.seed, placeholder: 'seed', oninput: () => { st.seed = seedIn.value.replace(/\D/g, ''); touch(); } });
    const kfBox = h('div', { class: 'stack' }, field('Consistency', kfMode), kfHint, field('Reference', chainRef), kfStr, seedMode, seedIn);
    const vis = () => {
      chainRef.parentElement && (chainRef.closest('label').style.display = st.kf_mode === 'chained' ? '' : 'none'); kfStr.style.display = st.kf_mode === 'chained' ? '' : 'none';
      kfHint.textContent = { independent: 'Every shot gets its own seed — most variety, least continuity.', shared: 'All shots share one noise seed — they keep palette, layout feel and (usually) the same character. Best default.', chained: 'Each shot is img2img from a reference keyframe — strongest identity lock, less framing variety.' }[st.kf_mode];
    };
    const kfAcc = accordion('Keyframes & consistency', 'image', [kfBox], true, '');
    setTimeout(vis);

    const effSel = h('select', { onchange: () => { st.trans_effect = effSel.value; touch(); } }, Object.entries(S.lib.effects).map(([k, v]) => h('option', { value: k, selected: k === st.trans_effect }, v)));
    const effField = field('Effect', effSel);
    const trStr = slider({ label: 'Refine strength', min: .25, max: .8, step: .05, value: st.trans_strength, fmt: (v) => v.toFixed(2), onInput: set('trans_strength') });
    const trVid = toggle('Temporal repaint (video model)', st.trans_video !== false, (v) => { st.trans_video = v; touch(); vidStr.style.display = v ? '' : 'none'; },
      'The video model repaints the whole transition at once, so detail and texture stay consistent from frame to frame. Off = repaint each frame on its own.');
    const vidStr = slider({ label: 'Video repaint strength', min: .15, max: .7, step: .05, value: st.trans_video_strength, fmt: (v) => v.toFixed(2), onInput: set('trans_video_strength'),
      hint: 'Low keeps the camera-tracked frames as they are; high lets the model redraw more.' });
    const morphStr = slider({ label: 'Morph strength (unrelated shots)', min: .5, max: .9, step: .05, value: st.trans_morph_strength, fmt: (v) => v.toFixed(2), onInput: set('trans_morph_strength'),
      hint: 'When two shots share nothing to track, the video model generates the in-between: a crossfade repainted so one scene evolves into the other. Higher = more generated, lower = closer to a blend.' });
    const trMethod = seg([['flow', 'Camera + flow'], ['morph', 'Latent morph'], ['blend', 'Blend + refine'], ['fade', 'Crossfade'], ['effect', 'Effect']], st.trans_method, (v) => { st.trans_method = v; touch(); trHint(); });
    const trHintEl = h('div', { class: 'hint' });
    const trHint = () => { trHintEl.textContent = { flow: 'Tracks the camera move between the two shots (zoom, pan, roll) and the motion left over, builds each in-between from that, then a light repaint restores detail. The in-betweens are real frames of one continuous move; shots that do not match fall back to a short, sharp dissolve.', morph: 'Slerps the noise and lerps the prompt embeddings between shots: every frame is a real generation, so motion looks like a smooth morph.', blend: 'Crossfades the two keyframes, then img2img repaints the blend into a coherent frame. Works with any consistency mode.', fade: 'Plain pixel crossfade. Instant, no GPU.', effect: 'Cinematic pixel effects (wipes, pushes, zooms, dips). Instant, no GPU, and you can tweak and re-run freely.' }[st.trans_method]; effField.style.display = st.trans_method === 'effect' ? '' : 'none'; trVid.style.display = st.trans_method === 'flow' ? '' : 'none'; morphStr.style.display = (st.trans_method === 'flow' && st.trans_video !== false) ? '' : 'none'; vidStr.style.display = (st.trans_method === 'flow' && st.trans_video !== false) ? '' : 'none'; trStr.style.display = (st.trans_method === 'blend' || st.trans_method === 'flow') ? '' : 'none'; };
    const easeSel = h('select', { onchange: () => { st.ease = easeSel.value; touch(); } }, [['in_out', 'Ease in-out'], ['linear', 'Linear'], ['in', 'Ease in'], ['out', 'Ease out']].map(([v, l]) => h('option', { value: v, selected: v === st.ease }, l)));
    const trAcc = accordion('Transitions', 'arrow', [
      slider({ label: 'Frames between shots', min: 0, max: 24, value: st.trans_frames, onInput: (v) => { st.trans_frames = v; touch(); drawShots(); }, hint: '0 = hard cut. Total frames = shots + (shots−1) × this.' }),
      field('Method', trMethod), trHintEl, effField, trVid, vidStr, morphStr, trStr, field('Easing', easeSel)], true, '');
    trHint();

    const qc = qualityControls(st.quality, () => { touch(); qualAcc.sum(st.quality.enabled ? 'on' : 'off'); });
    const qualAcc = accordion('Quality loop (keyframes)', 'sparkles', [qc, h('div', { class: 'hint' }, 'Applied to every keyframe, before it is used as a reference for the next shots. Transition frames are not inspected.')], false, st.quality.enabled ? 'on' : 'off');

    const loop = seg([['loop', 'Loop'], ['once', 'Once'], ['pingpong', 'Ping-pong']], st.loop, set('loop'));
    const layout = h('select', { onchange: () => { st.sheet_layout = layout.value; touch(); } }, [['comic', 'Comic page'], ['grid', 'Grid'], ['filmstrip', 'Filmstrip'], ['column', 'Column'], ['sprite', 'Sprite sheet']].map(([v, l]) => h('option', { value: v, selected: v === st.sheet_layout }, l)));
    const motionSel = h('select', { onchange: () => { st.motion = motionSel.value; touch(); } }, Object.entries(S.lib.motions).map(([k, v]) => h('option', { value: k, selected: k === st.motion }, v)));
    const smoothSeg = seg([[1, 'Off'], [2, '×2'], [3, '×3'], [4, '×4']], st.smooth, set('smooth'));
    const hdSeg = seg([[1, 'Off'], [2, '×2'], [3, '×3']], st.export_scale || 1, set('export_scale'));
    const outAcc = accordion('Output', 'film', [
      h('div', { class: 'grid2' }, slider({ label: 'FPS', min: 4, max: 30, value: st.fps, onInput: set('fps') }), slider({ label: 'Hold', min: 100, max: 3000, step: 100, value: st.hold_ms, fmt: (v) => `${v}ms`, onInput: set('hold_ms') })),
      field('Playback', loop),
      field('Camera motion on holds', motionSel, 'A slow zoom or pan while each keyframe is held. You can override it per shot.'),
      slider({ label: 'Motion amount', min: .04, max: .3, step: .02, value: st.motion_amount, fmt: (v) => v.toFixed(2), onInput: set('motion_amount') }),
      slider({ label: 'Living shot strength', min: .3, max: .9, step: .05, value: st.alive_strength, fmt: (v) => v.toFixed(2), onInput: set('alive_strength'),
        hint: 'Only for "Living shots": 0.45 barely moves, 0.65 is natural, 0.8 moves a lot and may repaint parts of the picture.' }),
      field('Living shot motion words', h('input', { type: 'text', value: st.alive_prompt || '', onchange: (e) => { st.alive_prompt = e.target.value; touch(); } }), 'How things should move: wind, waves, flickering light…'),
      field('HD export (super-resolution)', hdSeg, 'A small neural upscaler sharpens every frame of the MP4 (about 0.2 s per frame on the GPU): the picture is 2x the size with real edge detail, not just stretched.'),
      field('Smooth with optical flow', smoothSeg, 'Inserts in-between frames around transitions by warping along motion, for a higher frame rate from few generated frames.'),
      field('Sheet layout', layout),
      h('div', { class: 'grid2' }, slider({ label: 'Columns', min: 1, max: 8, value: st.sheet_cols, onInput: set('sheet_cols') }), slider({ label: 'Cell', min: 192, max: 640, step: 32, value: st.sheet_cell, fmt: (v) => `${v}px`, onInput: set('sheet_cell') })),
      h('div', { class: 'grid2' }, slider({ label: 'Border', min: 0, max: 10, value: st.sheet_border, onInput: set('sheet_border') }), slider({ label: 'Radius', min: 0, max: 32, value: st.sheet_radius, onInput: set('sheet_radius') })),
    ], false, '');

    // ---- story bible: cast with canonical looks + continuity engine
    const castBox = h('div', { class: 'stack', style: { gap: '10px' } });
    drawCastFn = () => {
      clear(castBox);
      d.cast.forEach((c) => {
        const name = h('input', { type: 'text', value: c.name, placeholder: 'Name', oninput: () => { c.name = name.value; touch(); }, onchange: () => drawShots() });
        const kind = h('select', { onchange: () => { c.kind = kind.value; touch(); } }, ['character', 'prop', 'setting'].map((k) => h('option', { value: k, selected: k === c.kind }, k)));
        const desc = h('textarea', { style: { minHeight: '58px' }, value: c.desc, placeholder: 'Fixed visual description — reused word for word in every shot', oninput: () => { c.desc = desc.value; touch(); refreshTokens(); } });
        const cands = h('div', { class: 'cands' }, (c.candidates || []).map((id) => h('img', { class: id === c.ref_image_id ? 'on' : '', src: thumbUrl(id), title: 'Click: use as canonical look · double-click: enlarge', onclick: () => { c.ref_image_id = id; touch(); drawCastFn(); }, ondblclick: () => openLightbox([id], 0) })));
        castBox.append(h('div', { class: 'castcard' },
          h('div', { class: 'grid2' }, name, kind), desc,
          (c.candidates || []).length ? cands : h('div', { class: 'tiny' }, 'No look yet — design one so every shot can reference it.'),
          h('div', { class: 'row' },
            h('button', { class: 'btn sm', onclick: () => run('cast', null, false, false, [c.id]) }, icon('wand'), (c.candidates || []).length ? 'Redesign look' : 'Design look'),
            h('span', { style: { flex: 1 } }),
            h('button', { class: 'btn sm ghost danger', title: 'Remove element', onclick: () => { d.cast = d.cast.filter((x) => x !== c); d.shots.forEach((sh) => { sh.cast = (sh.cast || []).filter((i) => i !== c.id); }); touch(); drawCastFn(); drawShots(); } }, icon('trash')))));
      });
      if (!d.cast.length) castBox.append(h('div', { class: 'tiny' }, 'No cast yet. Plan shots to have the language model propose characters, props and a setting, or add elements yourself.'));
      castBox.append(h('button', { class: 'btn', onclick: () => { d.cast.push({ id: `c${Math.random().toString(36).slice(2, 10)}`, name: `Element ${d.cast.length + 1}`, kind: 'character', desc: '', ref_image_id: null, candidates: [] }); touch(); drawCastFn(); drawShots(); } }, icon('plus'), 'Add element'));
    };
    drawCastFn();
    const contT = toggle('Continuity engine (reference attention)', st.continuity, (v) => { st.continuity = v; touch(); },
      'Feeds each element’s canonical image into every denoising step, so the same character, outfit and props carry across shots and transitions. About 2.5× slower per image — and worth it. Use @Name in a shot prompt to place an element’s description exactly.');
    const castAcc = accordion('Cast & continuity', 'layers', [
      castBox, contT,
      slider({ label: 'Element strength', min: 0, max: 1, step: .05, value: st.cast_strength, fmt: (v) => v.toFixed(2), onInput: set('cast_strength'), hint: 'How strongly cast looks are enforced in keyframes. Lower lets the shot prompt override more.' }),
      slider({ label: 'Previous-shot carry-over', min: 0, max: .8, step: .05, value: st.prev_strength, fmt: (v) => v.toFixed(2), onInput: set('prev_strength'), hint: 'Pulls lighting, palette and setting from the previous keyframe so the story flows.' }),
      slider({ label: 'Transition continuity', min: 0, max: 1, step: .05, value: st.trans_ref, fmt: (v) => v.toFixed(2), onInput: set('trans_ref'), hint: 'Each in-between frame references both neighbouring keyframes plus the cast.' }),
    ], true, `${d.cast.length} elements`);

    const sceneAcc = accordion('Scene', 'sparkles', [field('Scene prompt', scene), nS, field('Sequence type', arc), llmOn, planBtn, field('Setting / scene anchor', anchor)], true, '');

    addTip(sceneAcc, 'Describe the scene, then Plan shots. The language model writes a story bible and one beat per shot.');
    addTip(castAcc, 'Each element has one fixed description and one canonical look that every shot references, so characters stay consistent.');
    addTip(lookAcc, 'Shared style, frame size and sampler for every frame of the story.');
    addTip(qualAcc, 'Repairs faces and hands on each keyframe before it becomes a reference for the next shots.');
    addTip(kfAcc, 'Shared seed keeps layout feel; independent gives variety; chained img2img locks identity hardest.');
    addTip(trAcc, 'How shots flow into each other: AI morph or blend, or instant cinematic effects. Customise single pairs with the gear icon.');
    addTip(outAcc, 'Playback, camera motion on holds, optical-flow smoothing and the storyboard sheet layout.');
    el.go = h('button', { class: 'btn primary big', onclick: () => run('all') }, icon('zap'), 'Generate storyboard');
    el.cast = h('button', { class: 'btn', style: { flex: 1 }, onclick: () => run('cast', null, false, false) }, 'Cast looks');
    el.kf = h('button', { class: 'btn', style: { flex: 1 }, onclick: () => run('keyframes', null, true) }, 'Keyframes only');
    el.tr = h('button', { class: 'btn', style: { flex: 1 }, onclick: () => run('transitions') }, 'Transitions only');
    el.an = h('button', { class: 'btn', style: { flex: 1 }, title: 'Re-run the video model on every shot (set Camera motion to Living shots first)', onclick: () => run('animate') }, 'Living shots only');
    el.stop = h('button', { class: 'btn big danger', style: { display: 'none' }, onclick: () => api('/api/jobs/cancel-all', { method: 'POST' }) }, icon('stop'), 'Stop');
    clear(controls).append(
      h('div', { class: 'scroll' }, sceneAcc, castAcc, lookAcc, qualAcc, kfAcc, trAcc, outAcc),
      h('div', { class: 'dock' }, el.go, el.stop, h("div", { class: "row" }, el.cast, el.kf, el.tr, el.an)));
    drawShots();
    if (jobRunning()) setRunning(true);
  }

  actions.demoStory = async () => {
    await saveNow();
    const id = () => `c${Math.random().toString(36).slice(2, 10)}`;
    const mara = id(), lantern = id(), smoke = id();
    const sh = (caption, prompt, cast) => ({ caption, prompt, seed: null, image_id: null, cast });
    P = { name: 'Demo · The Lantern Keeper', data: {
      scene: 'A young lighthouse keeper named Mara with a red lantern and her old grey cat Smoke, on the last stormy night before the lighthouse goes automatic',
      anchor: 'storm-lashed lighthouse on a rocky coast, dusk, rain, moody light', arc: 'cinematic', n: 5, trans: {}, outputs: null, settings: newSettings(),
      cast: [
        { id: mara, name: 'Mara', kind: 'character', desc: 'young woman, short dark hair, round glasses, mustard yellow raincoat with hood, green scarf', ref_image_id: null, candidates: [] },
        { id: lantern, name: 'Lantern', kind: 'prop', desc: 'antique brass lantern with a glowing red glass', ref_image_id: null, candidates: [] },
        { id: smoke, name: 'Smoke', kind: 'character', desc: 'old grey tabby cat with amber eyes', ref_image_id: null, candidates: [] }],
      shots: [
        sh('Arrival', 'wide shot, walking up a stormy cliff path toward the lighthouse', [mara, lantern]),
        sh('Doorway', 'medium shot, standing in a stone doorway, rain falling', [mara, smoke]),
        sh('The climb', 'low angle, climbing a spiral staircase inside the tower', [mara, lantern]),
        sh('The lamp', 'close-up portrait, lighting the great lamp, golden glow', [mara]),
        sh('Dawn', 'wide shot, sitting on the gallery rail at sunrise, calm sea, cat beside her', [mara, smoke])],
    } };
    await saveNow(); projects = await api('/api/projects'); normalize(); rebuild(); toast('Demo loaded — press “Generate storyboard”');
  };
  root.append(controls, board);
  return { show: () => { if (!P) loadProjects(); }, ready: () => !!P };
}
