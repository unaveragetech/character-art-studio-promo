import {
  S, h, $, icon, api, bus, clear, connectWS, actions, closeLightbox, lightboxOpen, lightboxStep, toast,
} from './core.js';
import { initCreate } from './create.js';
import { initGallery } from './gallery.js';
import { initStory } from './story.js';
import { initEdit } from './edit.js';
import { initVoice } from './voice.js';
import { initVfx } from './vfx.js';
import { openModels } from './models.js';
import { openAbout } from './about.js';
import { initHelp, openGuide, startTour, tourSeen } from './help.js';

const VIEWS = [
  ['create', 'Create', 'sparkles', 'Create', 'Text and image to image'],
  ['gallery', 'Gallery', 'grid', 'Gallery', 'Everything you have made'],
  ['edit', 'Edit', 'edit', 'Edit', 'Paint, extend, upscale and grade'],
  ['story', 'Story', 'film', 'Storyboard', 'Scenes, keyframes and transitions'],
  ['voice', 'Voice', 'mic', 'Voice', 'CPU speech with emotion for every character'],
  ['vfx', 'VFX', 'zap', 'VFX', 'GPU-rendered 3D effects (vork engine)'],
];

async function boot() {
  [S.lib, S.status] = await Promise.all([api('/api/library-data'), api('/api/status')]);
  // the active model's own steps / guidance / sampler: a 4-step model run at 2 steps is half as sharp, so nothing may default to a stale number
  try {
    const ms = await api('/api/models');
    const act = ms.models.find((m) => m.active) || ms.models.find((m) => m.id === ms.fallback);
    S.mdef = act ? { id: act.id, steps: act.steps, guidance: act.guidance, scheduler: act.scheduler } : null;
  } catch { S.mdef = null; }

  const rail = $('#rail'), title = $('#title'), views = {};
  const pill = $('#enginepill'), meter = $('#vrammeter');
  const mods = {};

  VIEWS.forEach(([id, label, ic]) => {
    rail.insertBefore(h('button', { class: 'nav', 'data-v': id, onclick: () => goto(id) }, icon(ic), label), $('#spacer'));
    views[id] = $(`#v-${id}`);
  });
  mods.create = initCreate(views.create);
  mods.gallery = initGallery(views.gallery);
  mods.edit = initEdit(views.edit);
  mods.story = initStory(views.story);
  mods.voice = initVoice(views.voice);
  mods.vfx = initVfx(views.vfx);

  function goto(id) {
    Object.entries(views).forEach(([k, v]) => v.classList.toggle('active', k === id));
    rail.querySelectorAll('.nav').forEach((n) => n.classList.toggle('active', n.dataset.v === id));
    const v = VIEWS.find((x) => x[0] === id);
    title.replaceChildren(v[3], h('small', {}, v[4]));
    mods[id].show && mods[id].show();
    try { localStorage.setItem('cas.view', id); } catch { /* ignore */ }
  }
  actions.goto = goto;
  let start = 'create';
  try { start = localStorage.getItem('cas.view') || 'create'; } catch { /* ignore */ }
  goto(VIEWS.some((v) => v[0] === start) ? start : 'create');

  // ---- status pill
  const gb = (b) => (b / 2 ** 30).toFixed(1);
  const paintStatus = () => {
    const e = S.status.engine;
    pill.innerHTML = '';
    pill.append(h('span', { class: `dot ${e.state}` }), e.state === 'ready' ? `${e.model_name || 'Model'} · ${e.device.toUpperCase()}` : e.message, icon('chev', 'chev'));
    if (e.vram && e.vram.total) {
      const used = e.vram.total - e.vram.free;
      meter.querySelector('b').style.width = `${(used / e.vram.total) * 100}%`;
      meter.title = `VRAM ${gb(used)} / ${gb(e.vram.total)} GB in use`;
      meter.style.display = '';
    }
  };
  pill.style.cursor = 'pointer';
  pill.title = 'Choose the image model';
  pill.addEventListener('click', openModels);
  paintStatus();
  bus.on('ws_down', () => {
    pill.innerHTML = '';
    pill.append(h('span', { class: 'dot error' }), 'Server stopped, reconnecting…');
    toast('The studio server stopped. Reconnecting… (a job that was running is lost)', 'err');
  });
  bus.on('ws_up', async () => {
    try { S.status = await api('/api/status'); paintStatus(); } catch { /* still starting */ }
    toast('The studio server is back. Re-run the job that was interrupted.');
  });
  bus.on('modelchanged', async () => { S.status = await api('/api/status'); paintStatus(); });
  bus.on('model', (ev) => { S.mdef = { id: ev.model.id, steps: ev.model.steps, guidance: ev.model.guidance, scheduler: ev.model.scheduler }; });
  bus.on('ping', (ev) => { S.status.engine = { ...S.status.engine, state: ev.engine, message: ev.message, vram: ev.vram }; paintStatus(); });
  const poll = setInterval(async () => { S.status = await api('/api/status'); paintStatus(); if (S.status.engine.state === 'ready') clearInterval(poll); }, 1500);

  // ---- queue drawer
  const queue = $('#queue');
  const cards = new Map();
  bus.on('job', (ev) => {
    const j = ev.job;
    let c = cards.get(j.id);
    if (!c) {
      c = { el: h('div', { class: 'card qcard' }), timer: null };
      cards.set(j.id, c); queue.append(c.el);
    }
    const pct = j.total ? Math.round((j.done / j.total) * 100) : 0;
    c.el.className = `card qcard ${j.state}`;
    const active = ['queued', 'running'].includes(j.state);
    clear(c.el).append(
      h('div', { class: 'qh' }, h('span', {}, j.title),
        active ? h('button', { class: 'btn sm icon ghost', onclick: () => api(`/api/jobs/${j.id}/cancel`, { method: 'POST' }) }, icon('x')) : h('span', { class: 'tiny' }, j.state)),
      h('div', { class: 'qm' }, j.state === 'running' ? `${j.message}${j.total ? ` · ${j.done}/${j.total}` : ''}` : j.message),
      ...(active || j.state === 'error' ? [h('div', { class: 'qbar' }, h('b', { style: { width: `${j.state === 'error' ? 100 : Math.max(pct, 3)}%` } }))] : []));
    if (!['queued', 'running'].includes(j.state)) {
      clearTimeout(c.timer);
      c.timer = setTimeout(() => { c.el.remove(); cards.delete(j.id); }, j.state === 'error' ? 9000 : 1800);
    }
  });

  // ---- keyboard
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { if (lightboxOpen()) closeLightbox(); else document.querySelectorAll('.overlay').forEach((o) => o.remove()); }
    if (lightboxOpen() && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) lightboxStep(e.key === 'ArrowLeft' ? -1 : 1);
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && views.create.classList.contains('active')) { e.preventDefault(); mods.create.generate(); }
  });

  connectWS();
  initHelp();
  $('#topbtns').append(h('button', { class: 'btn sm', title: 'Guided tour', onclick: startTour }, icon('play'), 'Tour'),
    h('button', { class: 'btn sm', title: 'Guide and shortcuts (?)', onclick: () => openGuide() }, icon('sparkles'), 'Guide'),
    h('button', { class: 'btn sm', title: 'Credits and licence', onclick: openAbout }, 'About'));
  if (!tourSeen()) setTimeout(startTour, 1600);
  if (S.status.engine.state === 'error') toast(S.status.engine.message, 'err');
}

boot().catch((e) => {
  document.body.append(h('pre', { style: { position: 'fixed', inset: '20px', color: '#fb7185', zIndex: 99 } }, `Failed to start: ${e.stack || e}`));
});
