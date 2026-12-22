import {
  S, h, icon, api, bus, clear, clamp, toast, field, slider, seg, toggle, accordion, modal, thumbUrl, fileUrl,
  openLightbox, actions, hint,
} from './core.js';

const ADJ = [
  ['exposure', 'Exposure', -2, 2, .05], ['brightness', 'Brightness', -1, 1, .02], ['contrast', 'Contrast', -1, 1, .02],
  ['highlights', 'Highlights', -1, 1, .02], ['shadows', 'Shadows', -1, 1, .02], ['saturation', 'Saturation', -1, 1, .02],
  ['hue', 'Hue shift', -180, 180, 2], ['temperature', 'Temperature', -1, 1, .02], ['tint', 'Tint', -1, 1, .02],
  ['clarity', 'Clarity', -1, 1, .02], ['sharpen', 'Sharpen', 0, 1, .02], ['vignette', 'Vignette', 0, 1, .02], ['grain', 'Film grain', 0, 1, .02],
];
const LOOKS = {
  'Cinematic': { contrast: .25, saturation: .1, temperature: .15, tint: -.1, vignette: .35, shadows: -.2 },
  'Warm film': { temperature: .35, contrast: .15, saturation: -.1, grain: .3, vignette: .25, highlights: -.1 },
  'Punchy': { contrast: .35, saturation: .35, clarity: .4, sharpen: .3 },
  'Faded': { contrast: -.25, saturation: -.25, brightness: .08, temperature: .1, grain: .2 },
  'Mono': { saturation: -1, contrast: .3, vignette: .3, grain: .25 },
  'Cool night': { temperature: -.4, exposure: -.3, contrast: .2, vignette: .4, saturation: .1 },
};
const EDIT_CHIPS = [
  ['Remove it', 'plain empty background, nothing there, seamless'], ['Fix hands', 'natural hand, five fingers, detailed'],
  ['Add detail', 'highly detailed, intricate, sharp focus'], ['Change colour', 'vivid red'], ['Add light', 'warm glowing light, soft glow'],
];

export function initEdit(root) {
  let src = null;                      // image record being edited
  let tool = 'paint';
  const trail = [];                    // visited source ids (history)
  const results = [];                  // records produced this session
  const mine = new Set();
  const A = Object.fromEntries(ADJ.map(([k]) => [k, 0]));
  const P = { prompt: '', blend: true, creativity: .9, context: .25, count: 1, brush: 40, erase: false, seamless: true, mode: 'change' };
  const ST = { rotate: 0, scale: 1, flip: false, anchor: 'center', shadow: .35, harmonize: .3, match: .35, stickerId: null, stickerName: '' };
  const X = { left: 0, top: 0, right: 0, bottom: 0, prompt: '' };
  const U = { scale: 2, strength: .4, sharpen: .2 };
  const V = { count: 4, strength: .5, spread: .25 };
  const FC = { strength: .5, max_faces: 4 };
  const AN = { motion: '', prompt: '', frames: 16, strength: .65, fps: 12, loop: 'loop' };
  const T = { rotate: 0, flip_h: false, flip_v: false, crop_aspect: '', resize_w: '' };

  // ---------------------------------------------------------- stage
  const img = h('img', { class: 'editimg', draggable: false });
  const maskView = h('canvas', { class: 'maskcv' });
  const maskData = document.createElement('canvas');           // transparent, white strokes
  const wrap = h('div', { class: 'editwrap' }, img, maskView);
  const stage = h('div', { class: 'editstage' }, wrap);
  const empty = h('div', { class: 'empty' }, h('div', { class: 'orb' }, icon('edit')), h('h2', {}, 'Pick an image to edit'),
    h('div', {}, 'Choose an image from your gallery or drop one here. Every edit is saved as a new image, so you can always step back.'),
    h('button', { class: 'btn primary', style: { marginTop: 16 }, onclick: () => pick() }, icon('image'), 'Choose image'));
  const holder = h('div', { class: 'editholder' }, empty, stage);
  const trailBox = h('div', { class: 'strip', style: { minHeight: '92px' } });
  const info = h('div', { class: 'tiny mono' });
  const brushCursor = h('div', { class: 'brushcur' });
  wrap.append(brushCursor);
  let undo = [];

  const fit = () => {
    if (!src) return;
    const sw = holder.clientWidth - 40, sh = holder.clientHeight - 40;
    const k = Math.min(sw / src.w, sh / src.h, 2);
    wrap.style.width = `${Math.round(src.w * k)}px`; wrap.style.height = `${Math.round(src.h * k)}px`;
  };
  new ResizeObserver(fit).observe(holder);

  function setSource(rec, push = true) {
    src = rec;
    if (push && trail[trail.length - 1] !== rec.id) trail.push(rec.id);
    empty.style.display = 'none'; stage.style.display = '';
    img.src = fileUrl(rec);
    maskData.width = maskView.width = Math.min(rec.w, 1024); maskData.height = maskView.height = Math.round(maskData.width * rec.h / rec.w);
    undo = []; paintView(); fit();
    info.textContent = `${rec.w}×${rec.h} · ${rec.kind}${rec.params.tool ? ` · ${rec.params.tool}` : ''}`;
    drawTrail(); if (tool === 'adjust') preview();
    sizeHint();
  }
  function drawTrail() {
    clear(trailBox);
    results.slice(0, 24).forEach((r) => trailBox.append(h('div', { class: `t ${src && src.id === r.id ? 'sel' : ''}`, title: `${r.params.tool || 'image'} — click to continue from this`, onclick: () => setSource(r) }, h('img', { src: thumbUrl(r.id) }))));
    if (!results.length) trailBox.append(h('div', { class: 'tiny', style: { padding: '24px 4px' } }, 'Your edits will appear here. Click one to continue from it.'));
  }

  // ---------------------------------------------------------- mask painting
  const paintView = () => {
    const c = maskView.getContext('2d');
    c.clearRect(0, 0, maskView.width, maskView.height);
    c.globalCompositeOperation = 'source-over'; c.drawImage(maskData, 0, 0);
    c.globalCompositeOperation = 'source-in'; c.fillStyle = 'rgba(236,72,153,.55)'; c.fillRect(0, 0, maskView.width, maskView.height);
    c.globalCompositeOperation = 'source-over';
  };
  const toImg = (e) => { const r = maskView.getBoundingClientRect(); return [(e.clientX - r.left) * maskView.width / r.width, (e.clientY - r.top) * maskView.height / r.height, r]; };
  let painting = false, last = null;
  const dab = (x, y) => {
    const c = maskData.getContext('2d'); const r = brushPx() / 2;
    c.globalCompositeOperation = P.erase ? 'destination-out' : 'source-over'; c.fillStyle = '#fff'; c.strokeStyle = '#fff'; c.lineCap = 'round'; c.lineWidth = r * 2;
    if (last) { c.beginPath(); c.moveTo(last[0], last[1]); c.lineTo(x, y); c.stroke(); }
    c.beginPath(); c.arc(x, y, r, 0, Math.PI * 2); c.fill(); last = [x, y]; paintView();
  };
  const brushPx = () => P.brush * (maskView.width / Math.max(1, maskView.getBoundingClientRect().width));
  maskView.addEventListener('pointerdown', (e) => {
    if (tool !== 'paint') return;
    maskView.setPointerCapture(e.pointerId); painting = true; last = null;
    undo.push(maskData.getContext('2d').getImageData(0, 0, maskData.width, maskData.height)); if (undo.length > 20) undo.shift();
    const [x, y] = toImg(e); dab(x, y);
  });
  maskView.addEventListener('pointermove', (e) => {
    const [x, y, r] = toImg(e);
    Object.assign(brushCursor.style, { width: `${P.brush}px`, height: `${P.brush}px`, left: `${e.clientX - r.left}px`, top: `${e.clientY - r.top}px`, display: tool === 'paint' ? 'block' : 'none' });
    if (painting) dab(x, y);
  });
  maskView.addEventListener('pointerup', () => { painting = false; last = null; });
  maskView.addEventListener('pointerleave', () => { brushCursor.style.display = 'none'; });
  const clearMask = () => { maskData.getContext('2d').clearRect(0, 0, maskData.width, maskData.height); paintView(); };
  const invertMask = () => {
    const c = maskData.getContext('2d'); const cur = document.createElement('canvas'); cur.width = maskData.width; cur.height = maskData.height; cur.getContext('2d').drawImage(maskData, 0, 0);
    c.globalCompositeOperation = 'source-over'; c.fillStyle = '#fff'; c.fillRect(0, 0, maskData.width, maskData.height); c.globalCompositeOperation = 'destination-out'; c.drawImage(cur, 0, 0); c.globalCompositeOperation = 'source-over'; paintView();
  };
  const hasMask = () => { const d = maskData.getContext('2d').getImageData(0, 0, maskData.width, maskData.height).data; for (let i = 3; i < d.length; i += 16) if (d[i] > 20) return true; return false; };
  const exportMask = () => { const o = document.createElement('canvas'); o.width = maskData.width; o.height = maskData.height; const c = o.getContext('2d'); c.fillStyle = '#000'; c.fillRect(0, 0, o.width, o.height); c.drawImage(maskData, 0, 0); return o.toDataURL('image/png'); };
  window.addEventListener('keydown', (e) => {
    if (!root.classList.contains('active') || tool !== 'paint' || /input|textarea|select/i.test(e.target.tagName)) return;
    if (e.key === '[') { P.brush = clamp(P.brush - 6, 6, 200); brushS.set(P.brush); } else if (e.key === ']') { P.brush = clamp(P.brush + 6, 6, 200); brushS.set(P.brush); }
    else if (e.key.toLowerCase() === 'e') { P.erase = !P.erase; eraseT.set(P.erase); } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { const s = undo.pop(); if (s) { maskData.getContext('2d').putImageData(s, 0, 0); paintView(); } }
  });

  // ---------------------------------------------------------- jobs
  async function run(path, body, label) {
    if (!src) return toast('Choose an image first', 'err');
    try { const j = await api(path, { method: 'POST', body: { id: src.id, ...body } }); mine.add(j.id); toast(`${label} started`); }
    catch (e) { toast(e.message, 'err'); }
  }
  bus.on('image', (ev) => {
    if (!mine.has(ev.job_id)) return;
    if (ev.image.kind === 'asset') results.push(ev.image); else results.unshift(ev.image);
    drawTrail();
  });
  bus.on('job', (ev) => {
    if (!mine.has(ev.job.id) || !['done', 'error', 'cancelled'].includes(ev.job.state)) return;
    if (ev.job.state === 'error') return toast(ev.job.error || 'Failed', 'err');
    if (ev.job.state === 'done' && results[0] && ev.job.kind === 'tool' && ev.job.title !== 'Variations') { setSource(results[0]); clearMask(); toast('Done — continuing from the result'); }
    else if (ev.job.state === 'done' && ev.job.kind === 'video') toast('Done — the GIF and MP4 are in your gallery');
    else if (ev.job.state === 'done') toast('Done — pick a variation below');
  });

  // ---------------------------------------------------------- tool panels
  const panel = h('div', { class: 'stack' });
  const sizeHintEl = h('div', { class: 'hint' });
  const sizeHint = () => {
    if (!src) return;
    const k = Math.min(U.scale, 4096 / Math.max(src.w, src.h));
    sizeHintEl.textContent = `${src.w}×${src.h} → ${Math.round(src.w * k)}×${Math.round(src.h * k)} px${k < U.scale ? ' (capped at 4096 px)' : ''} · about ${Math.max(2, Math.round((Math.round(src.w * k) / 384) * (Math.round(src.h * k) / 384) * .3))} s`;
  };
  let brushS, eraseT, adjImg = null, adjT;
  const drawPanel = () => {
    clear(panel);
    stage.classList.toggle('painting', tool === 'paint');
    maskView.style.display = tool === 'paint' ? '' : 'none';
    if (tool !== 'adjust' && src) img.src = fileUrl(src);
    if (tool === 'paint') {
      const sticker = P.mode === 'sticker';
      const prompt = h('textarea', { placeholder: sticker ? 'What should be added? e.g. a small orange cat sitting' : 'What should appear in the painted area? (leave empty to just re-render it)', value: P.prompt, oninput: () => { P.prompt = prompt.value; } });
      brushS = slider({ label: 'Brush size', min: 6, max: 200, value: P.brush, fmt: (v) => `${v}px`, onInput: (v) => { P.brush = v; } });
      eraseT = toggle('Eraser  (E)', P.erase, (v) => { P.erase = v; });
      const brushRow = [brushS, eraseT,
        h('div', { class: 'row' }, h('button', { class: 'btn sm', onclick: () => { const s = undo.pop(); if (s) { maskData.getContext('2d').putImageData(s, 0, 0); paintView(); } } }, 'Undo'), h('button', { class: 'btn sm', onclick: clearMask }, 'Clear'), h('button', { class: 'btn sm', onclick: invertMask }, 'Invert'))];
      const modeSeg = seg([['change', 'Change area'], ['sticker', 'Add as sticker']], P.mode, (v) => { P.mode = v; drawPanel(); });
      if (!sticker) {
        panel.append(modeSeg,
          hint('Paint over the area you want to change, describe what should be there, then apply. Only the painted area changes. To ADD an object, "Add as sticker" is far more reliable.'),
          ...brushRow, field('Prompt', prompt),
          h('div', { class: 'chips' }, EDIT_CHIPS.map(([l, t]) => h('span', { class: 'chip', onclick: () => { prompt.value = P.prompt = t; } }, l))),
          slider({ label: 'Creativity', min: .4, max: 1, step: .05, value: P.creativity, fmt: (v) => v.toFixed(2), onInput: (v) => { P.creativity = v; }, hint: '0.9 and above paints new content that blends with its surroundings. Lower values rework what is already there (good for fixes and re-lighting).' }),
          slider({ label: 'Context', min: .15, max: .8, step: .05, value: P.context, fmt: (v) => v.toFixed(2), onInput: (v) => { P.context = v; }, hint: 'How much of the surroundings the model sees around the painted area. Lower = the painted spot fills more of the frame, so new things come out bigger.' }),
          slider({ label: 'Variants', min: 1, max: 4, value: P.count, onInput: (v) => { P.count = v; } }),
          toggle('Keep the original style', P.blend, (v) => { P.blend = v; }),
          toggle('Blend seamlessly', P.seamless, (v) => { P.seamless = v; }, 'Matches the new paint to the lighting of its surroundings so there is no halo at the edge.'),
          h('button', { class: 'btn primary big', onclick: () => { if (!hasMask()) return toast('Paint the area you want to change first', 'err'); run('/api/tools/edit', { mask: exportMask(), prompt: P.prompt, strength: P.creativity, context: P.context, count: P.count, blend_original: P.blend, seamless: P.seamless }, 'Edit'); } }, icon('wand'), 'Apply edit'));
      } else {
        const libBtn = h('button', { class: 'btn sm', onclick: () => pickSticker() }, icon('image'), ST.stickerId ? `Using: ${ST.stickerName || 'library image'}` : 'Use an image from your library instead');
        panel.append(modeSeg,
          hint('Paint where it should go, say what to add. A separate picture of it is generated, cut out and placed in the painted area, with matched colours, a soft shadow and a light blend. The sticker is also saved to your gallery to reuse.'),
          ...brushRow, field('What to add', prompt),
          h('div', { class: 'row' }, libBtn, ST.stickerId ? h('button', { class: 'btn sm ghost', onclick: () => { ST.stickerId = null; ST.stickerName = ''; drawPanel(); } }, 'Generate a new one') : null),
          slider({ label: 'Size', min: .4, max: 1.6, step: .05, value: ST.scale, fmt: (v) => `${Math.round(v * 100)}%`, onInput: (v) => { ST.scale = v; }, hint: '100% fits the painted area; more or less scales around it.' }),
          slider({ label: 'Rotate', min: -45, max: 45, value: ST.rotate, fmt: (v) => `${v}°`, onInput: (v) => { ST.rotate = v; } }),
          field('Sits on', seg([['center', 'Centre of the area'], ['bottom', 'Bottom edge (stands)']], ST.anchor, (v) => { ST.anchor = v; })),
          toggle('Flip', ST.flip, (v) => { ST.flip = v; }),
          slider({ label: 'Shadow', min: 0, max: .8, step: .05, value: ST.shadow, fmt: (v) => v.toFixed(2), onInput: (v) => { ST.shadow = v; } }),
          slider({ label: 'Match colors', min: 0, max: 1, step: .05, value: ST.match, fmt: (v) => v.toFixed(2), onInput: (v) => { ST.match = v; }, hint: 'Pulls the sticker toward the brightness and tint of the scene around it.' }),
          slider({ label: 'Blend into the scene', min: 0, max: .5, step: .05, value: ST.harmonize, fmt: (v) => v.toFixed(2), onInput: (v) => { ST.harmonize = v; }, hint: '0 = a plain paste. Higher lets the model re-render a thin band around it so edges and light sit in the picture.' }),
          slider({ label: 'Variants', min: 1, max: 4, value: P.count, onInput: (v) => { P.count = v; } }),
          h('button', { class: 'btn primary big', onclick: () => {
            if (!hasMask()) return toast('Paint the area where the sticker should go', 'err');
            if (!ST.stickerId && !P.prompt.trim()) return toast('Describe what to add, or pick a library image', 'err');
            run('/api/tools/sticker', { mask: exportMask(), prompt: P.prompt, sticker_id: ST.stickerId, rotate: ST.rotate, scale: ST.scale, flip: ST.flip, anchor: ST.anchor, shadow: ST.shadow, harmonize: ST.harmonize, match: ST.match, count: P.count }, 'Sticker');
          } }, icon('wand'), 'Place sticker'));
      }
    } else if (tool === 'extend') {
      const num = (k, l) => slider({ label: l, min: 0, max: 768, step: 64, value: X[k], fmt: (v) => `${v}px`, onInput: (v) => { X[k] = v; } });
      const prompt = h('textarea', { placeholder: 'Optional: what is out there? (default: continue the scene)', value: X.prompt, oninput: () => { X.prompt = prompt.value; } });
      const ratios = h('div', { class: 'chips' }, [['16:9', 16 / 9], ['21:9', 21 / 9], ['4:3', 4 / 3], ['1:1', 1], ['9:16', 9 / 16]].map(([l, a]) => h('span', { class: 'chip', title: 'Extend the sides (or top and bottom) to reach this aspect ratio', onclick: () => {
        if (!src) return; const w = src.w, hh = src.h; X.left = X.right = X.top = X.bottom = 0;
        if (w / hh < a) { const add = Math.round((hh * a - w) / 2 / 64) * 64; X.left = X.right = clamp(add, 0, 768); } else { const add = Math.round((w / a - hh) / 2 / 64) * 64; X.top = X.bottom = clamp(add, 0, 768); }
        drawPanel();
      } }, `→ ${l}`)));
      panel.append(hint('Grow the canvas and let the model paint the new area so it continues the scene. Your original pixels are never changed.'), ratios,
        num('left', 'Left'), num('right', 'Right'), num('top', 'Top'), num('bottom', 'Bottom'), field('Prompt', prompt),
        h('button', { class: 'btn primary big', onclick: () => run('/api/tools/extend', { ...X }, 'Extend') }, icon('expand'), 'Extend canvas'));
    } else if (tool === 'upscale') {
      panel.append(hint('Enlarge up to 4096 px. The image is resized, then re-detailed tile by tile with feathered blending, so there are no seams.'),
        field('Scale', seg([[1.5, '1.5×'], [2, '2×'], [3, '3×'], [4, '4×']], U.scale, (v) => { U.scale = v; sizeHint(); })),
        slider({ label: 'Detail strength', min: .2, max: .6, step: .05, value: U.strength, fmt: (v) => v.toFixed(2), onInput: (v) => { U.strength = v; }, hint: 'Higher invents more texture; above 0.5 it starts repainting.' }),
        slider({ label: 'Sharpen', min: 0, max: 1, step: .05, value: U.sharpen, fmt: (v) => v.toFixed(2), onInput: (v) => { U.sharpen = v; } }),
        sizeHintEl, h('button', { class: 'btn primary big', onclick: () => run('/api/tools/upscale', { ...U }, 'Upscale') }, icon('expand'), 'Upscale'));
      sizeHint();
    } else if (tool === 'faces') {
      panel.append(hint('Faces in a medium or full-body picture are only 20-40 px wide, which Stable Diffusion draws as wax with odd eyes. This finds each face and re-renders it at full resolution, then blends it back. About 10 seconds; faces that are already large are left alone.'),
        slider({ label: 'Strength', min: .3, max: .8, step: .05, value: FC.strength, fmt: (v) => v.toFixed(2), onInput: (v) => { FC.strength = v; }, hint: 'Low keeps the face you have, high redraws it.' }),
        slider({ label: 'Most faces', min: 1, max: 8, value: FC.max_faces, onInput: (v) => { FC.max_faces = v; } }),
        h('button', { class: 'btn primary big', onclick: () => run('/api/tools/facefix', { ...FC }, 'Face detail') }, icon('sparkles'), 'Improve faces'));
    } else if (tool === 'animate') {
      const motionIn = h('input', { type: 'text', placeholder: 'how things move: wind in her hair, waves rolling, flickering firelight', value: AN.motion, oninput: (e) => { AN.motion = e.target.value; } });
      const promptIn = h('textarea', { style: { minHeight: '54px' }, placeholder: 'what the picture shows (blank = its own prompt)', value: AN.prompt, oninput: (e) => { AN.prompt = e.target.value; } });
      panel.append(hint('The video model brings the picture to life: hair, cloth, water, clouds and light move while it stays itself. Saved as a GIF and an MP4 in your gallery. Takes 10-30 seconds.'),
        field('Motion', motionIn), field('Picture prompt', promptIn),
        slider({ label: 'Strength', min: .4, max: .9, step: .05, value: AN.strength, fmt: (v) => v.toFixed(2), onInput: (v) => { AN.strength = v; }, hint: '0.45 barely moves, 0.65 is natural, 0.8 moves a lot and may repaint parts of the picture.' }),
        h('div', { class: 'grid2' }, slider({ label: 'Frames', min: 8, max: 32, value: AN.frames, onInput: (v) => { AN.frames = v; } }), slider({ label: 'FPS', min: 6, max: 24, value: AN.fps, onInput: (v) => { AN.fps = v; } })),
        field('Playback', seg([['loop', 'Loop'], ['pingpong', 'Ping-pong'], ['once', 'Once']], AN.loop, (v) => { AN.loop = v; })),
        h('button', { class: 'btn primary big', onclick: () => run('/api/video/animate', { asset_id: src && src.id, ...AN }, 'Animate') }, icon('film'), 'Bring to life'));
    } else if (tool === 'variations') {
      panel.append(hint('Explore around this image. Low strength = subtle changes, high = new compositions with the same idea.'),
        slider({ label: 'How many', min: 1, max: 12, value: V.count, onInput: (v) => { V.count = v; } }),
        slider({ label: 'Strength (centre)', min: .2, max: .8, step: .05, value: V.strength, fmt: (v) => v.toFixed(2), onInput: (v) => { V.strength = v; } }),
        slider({ label: 'Spread', min: 0, max: .4, step: .05, value: V.spread, fmt: (v) => v.toFixed(2), onInput: (v) => { V.spread = v; }, hint: 'Variations are spread from (centre − spread) to (centre + spread).' }),
        h('button', { class: 'btn primary big', onclick: () => run('/api/tools/variations', { ...V }, 'Variations') }, icon('dice'), 'Make variations'));
    } else if (tool === 'adjust') {
      const sl = ADJ.map(([k, l, lo, hi, st]) => { const s = slider({ label: l, min: lo, max: hi, step: st, value: A[k], fmt: (v) => (+v).toFixed(2), onInput: (v) => { A[k] = v; preview(); } }); return s; });
      panel.append(hint('Grade colour and tone with a live preview. Saves as a new image.'),
        h('div', { class: 'chips' }, Object.entries(LOOKS).map(([n, p]) => h('span', { class: 'chip', onclick: () => { ADJ.forEach(([k]) => { A[k] = p[k] || 0; }); drawPanel(); preview(); } }, n))), ...sl,
        h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => { ADJ.forEach(([k]) => { A[k] = 0; }); drawPanel(); preview(); } }, 'Reset'),
          h('button', { class: 'btn primary', style: { flex: 1 }, onclick: async () => {
            if (!src) return; const r = await api('/api/tools/adjust', { method: 'POST', body: { id: src.id, params: A } }); results.unshift(r); setSource(r); ADJ.forEach(([k]) => { A[k] = 0; }); drawPanel(); toast('Saved');
          } }, icon('save'), 'Save adjustment')));
      preview();
    } else if (tool === 'transform') {
      const rs = h('input', { type: 'number', min: 64, max: 4096, placeholder: 'width px (keeps aspect)', value: T.resize_w, oninput: () => { T.resize_w = rs.value; } });
      const ca = h('select', { onchange: () => { T.crop_aspect = ca.value; } }, [['', 'No crop'], ['1:1', '1:1'], ['4:3', '4:3'], ['3:4', '3:4'], ['3:2', '3:2'], ['2:3', '2:3'], ['16:9', '16:9'], ['9:16', '9:16'], ['21:9', '21:9']].map(([v, l]) => h('option', { value: v, selected: v === T.crop_aspect }, l)));
      panel.append(hint('Rotate, flip, centre-crop to an aspect ratio, or resize. Applied in that order.'),
        field('Rotate', seg([[0, '0°'], [90, '90° ↻'], [180, '180°'], [270, '90° ↺']], T.rotate, (v) => { T.rotate = v; })),
        h('div', { class: 'grid2' }, toggle('Flip horizontal', T.flip_h, (v) => { T.flip_h = v; }), toggle('Flip vertical', T.flip_v, (v) => { T.flip_v = v; })),
        field('Crop to aspect', ca), field('Resize', rs),
        h('button', { class: 'btn primary big', onclick: async () => {
          if (!src) return toast('Choose an image first', 'err');
          const r = await api('/api/tools/transform', { method: 'POST', body: { id: src.id, ops: { ...T, resize_w: +T.resize_w || 0, crop_aspect: T.crop_aspect || null } } });
          results.unshift(r); setSource(r); toast('Applied');
        } }, icon('check'), 'Apply'));
    }
  };
  function preview() {
    clearTimeout(adjT);
    adjT = setTimeout(async () => {
      if (!src || tool !== 'adjust') return;
      const r = await fetch('/api/tools/adjust', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: src.id, preview: true, params: A }) });
      if (!r.ok || tool !== 'adjust') return;
      img.src = URL.createObjectURL(await r.blob());
    }, 160);
  }

  const toolSeg = h('div', { class: 'tooltabs' });
  const TOOLS = [['paint', 'Paint', 'edit'], ['extend', 'Extend', 'expand'], ['upscale', 'Upscale', 'zap'], ['variations', 'Variants', 'dice'], ['adjust', 'Adjust', 'sliders'], ['transform', 'Crop', 'layers'], ['animate', 'Animate', 'film'], ['faces', 'Faces', 'sparkles']];
  const drawTabs = () => { clear(toolSeg); TOOLS.forEach(([id, l, ic]) => toolSeg.append(h('button', { class: tool === id ? 'on' : '', onclick: () => { tool = id; drawTabs(); drawPanel(); } }, icon(ic), l))); };

  async function pickSticker() {
    const list = h('div', { class: 'gridwrap pickgrid' });
    const m = modal(h('div', {}, h('h2', {}, 'Choose the sticker'), h('div', { class: 'tiny', style: { marginBottom: 10 } }, 'Transparent PNGs are used as they are; any other picture has its background removed first (the first time downloads a 170 MB segmentation model).'), list), true);
    const r = await api('/api/images?kind=asset,image&limit=120');
    r.items.sort((a, b) => ((b.tags || []).includes('sticker') ? 1 : 0) - ((a.tags || []).includes('sticker') ? 1 : 0));
    r.items.forEach((rec) => list.append(h('div', { class: 'tile', onclick: () => { ST.stickerId = rec.id; ST.stickerName = (rec.prompt || 'library image').slice(0, 24); m.close(); drawPanel(); } }, h('img', { src: thumbUrl(rec.id) }))));
    if (!r.items.length) list.append(h('div', { class: 'tiny' }, 'Nothing in the library yet.'));
  }

  async function pick() {
    const list = h('div', { class: 'gridwrap pickgrid' });
    const up = h('input', { type: 'file', accept: 'image/*', style: { display: 'none' }, onchange: async () => {
      const fd = new FormData(); fd.append('file', up.files[0]); const r = await fetch('/api/upload', { method: 'POST', body: fd }); const j = await r.json();
      const rec = await api('/api/import', { method: 'POST', body: { upload_id: j.upload_id } }); m.close(); results.unshift(rec); setSource(rec);
    } });
    const m = modal(h('div', {}, h('h2', {}, 'Choose an image to edit'), h('div', { class: 'row', style: { marginBottom: 12 } }, h('button', { class: 'btn', onclick: () => up.click() }, icon('upload'), 'Upload a file…'), up, h('span', { class: 'tiny' }, 'or pick from your library:')), list), true);
    const r = await api('/api/images?kind=image,keyframe,frame,raw,cast&limit=80');
    r.items.forEach((rec) => list.append(h('div', { class: 'tile', onclick: () => { m.close(); setSource(rec); } }, h('img', { src: thumbUrl(rec.id) }))));
    if (!r.items.length) list.append(h('div', { class: 'tiny' }, 'Nothing in the library yet — generate something first or upload a file.'));
  }

  const controls = h('div', { class: 'controls' },
    h('div', { class: 'scroll' },
      h('div', { class: 'srcbox' }, h('button', { class: 'btn', style: { flex: 1 }, onclick: () => pick() }, icon('image'), 'Choose image'), info),
      toolSeg, h('div', { style: { height: '14px' } }), panel));
  const board = h('div', { class: 'stage' }, holder,
    h('div', { class: 'row' }, h('div', { class: 'sectionh', style: { flex: 1, margin: 0 } }, 'Edit history'),
      h('button', { class: 'btn sm', onclick: () => src && openLightbox([src], 0) }, icon('expand'), 'Open'),
      h('button', { class: 'btn sm', onclick: () => { const i = trail.lastIndexOf(src && src.id); if (i > 0) api(`/api/images/${trail[i - 1]}`).then((r) => setSource(r, false)); } }, icon('left'), 'Previous')),
    trailBox);
  root.append(controls, board);
  drawTabs(); drawPanel(); drawTrail(); stage.style.display = 'none';

  actions.edit = (rec) => { actions.goto('edit'); setSource(rec); };
  return { show: () => fit() };
}
