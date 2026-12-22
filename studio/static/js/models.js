import { S, h, icon, api, bus, clear, toast, field, modal } from './core.js';

const ROLE = { fallback: ['Always the fallback', 'ok'], recommended: ['Recommended', 'hot'], fast: ['Fastest', ''], quality: ['Quality', ''], custom: ['Yours', ''] };

export async function openModels() {
  const list = h('div', { class: 'modelgrid' });
  const results = h('div', { class: 'modelresults' });
  const state = h('div', { class: 'tiny' });
  const search = h('input', { type: 'search', placeholder: 'Search Hugging Face, e.g. "lcm dreamshaper" or "anime turbo"' });
  const repo = h('input', { type: 'text', placeholder: 'owner/name' });
  const nm = h('input', { type: 'text', placeholder: 'display name (optional)' });
  const steps = h('input', { type: 'number', min: 1, max: 12, value: 4 });
  const cfg = h('input', { type: 'number', min: 0, max: 8, step: 0.1, value: 0 });
  const sched = h('select', {}, ...Object.entries(S.lib.schedulers).map(([k, v]) => h('option', { value: k }, v)));
  const loraRepo = h('input', { type: 'text', placeholder: 'few-step LoRA repo (optional), e.g. latent-consistency/lcm-lora-sdv1-5' });
  const loraFile = h('input', { type: 'text', placeholder: 'LoRA file, e.g. pytorch_lora_weights.safetensors' });
  let data = null;
  let vdata = null;
  const vlist = h('div', { class: 'modelgrid' });

  const draw = () => {
    clear(list);
    data.models.forEach((m) => {
      const [label, cls] = ROLE[m.role] || ['', ''];
      const btn = m.active
        ? h('button', { class: 'btn sm', disabled: true }, icon('check'), 'In use')
        : h('button', { class: 'btn sm primary', onclick: () => pick(m) }, m.installed ? 'Use this model' : `Download & use${m.download_gb ? ` (~${m.download_gb} GB)` : ''}`);
      list.append(h('div', { class: `mcard ${m.active ? 'active' : ''}` },
        h('div', { class: 'row' }, h('b', {}, m.name), label ? h('span', { class: `chip ${cls ? 'on' : ''}` }, label) : null, m.installed ? h('span', { class: 'tiny' }, 'on disk') : null),
        h('div', { class: 'tiny mono' }, `${m.family_name} · ${m.size}px · ${m.steps} step${m.steps > 1 ? 's' : ''}${m.speed ? ` · ${m.speed}` : ''} · ~${m.vram_gb} GB VRAM`),
        h('div', { class: 'mnote' }, m.note),
        m.ref === false ? h('div', { class: 'tiny' }, 'Reference consistency (storyboard cast, character views) is off for this model; those tools fall back to plain generation.') : null,
        h('div', { class: 'row' }, btn, m.role === 'custom' && !m.active ? h('button', { class: 'btn sm ghost', onclick: () => drop(m) }, icon('trash'), 'Remove') : null,
          h('a', { class: 'tiny', href: `https://huggingface.co/${m.repo}`, target: '_blank', rel: 'noopener' }, m.repo))));
    });
    state.textContent = data.notice || (data.state === 'ready' ? '' : data.message);
  };
  const drawVideo = () => {
    clear(vlist);
    vdata.models.forEach((m) => vlist.append(h('div', { class: `mcard ${m.active ? 'active' : ''}` },
      h('div', { class: 'row' }, h('b', {}, m.name), m.role === 'recommended' ? h('span', { class: 'chip on' }, 'Default') : null, m.installed ? h('span', { class: 'tiny' }, 'on disk') : null),
      h('div', { class: 'tiny mono' }, `${m.steps} steps · ${m.speed} · ~${m.vram_gb} GB VRAM while a video job runs`),
      h('div', { class: 'mnote' }, m.note),
      h('div', { class: 'row' }, m.active ? h('button', { class: 'btn sm', disabled: true }, icon('check'), 'In use')
        : h('button', { class: 'btn sm primary', onclick: () => pickVideo(m) }, m.installed ? 'Use this video model' : `Download & use video model (~${m.download_gb} GB)`)))));
  };
  async function pickVideo(m) {
    try {
      await api('/api/video/select', { method: 'POST', body: { id: m.id } });
      toast(m.installed ? `Loading ${m.name}…` : `Downloading ${m.name}…`);
      for (let i = 0; i < 1200; i++) {
        await new Promise((r) => setTimeout(r, 1500));
        vdata = await api('/api/video/models');
        state.textContent = vdata.message;
        if (vdata.state !== 'loading') break;
      }
      state.textContent = '';
      vdata = await api('/api/video/models'); drawVideo();
      toast(vdata.state === 'error' ? vdata.message : `${m.name} is ready`, vdata.state === 'error' ? 'err' : 'ok');
    } catch (e) { toast(e.message, 'err'); }
  }
  const load = async () => { data = await api('/api/models'); draw(); vdata = await api('/api/video/models'); drawVideo(); };

  async function pick(m) {
    try {
      await api('/api/models/select', { method: 'POST', body: { id: m.id } });
      toast(m.installed ? `Loading ${m.name}…` : `Downloading ${m.name} from Hugging Face…`);
      for (let i = 0; i < 1200; i++) {
        await new Promise((r) => setTimeout(r, 1500));
        S.status = await api('/api/status');
        bus.emit('ping', { engine: S.status.engine.state, message: S.status.engine.message, vram: S.status.engine.vram });
        state.textContent = S.status.engine.message;
        if (S.status.engine.state !== 'loading') break;
      }
      await load();
      const now = data.models.find((x) => x.active);
      if (S.status.engine.notice) toast(S.status.engine.notice, 'err');
      else if (now) toast(`${now.name} is ready`);
      if (now) bus.emit('model', { model: now });
      bus.emit('modelchanged', {});
    } catch (e) { toast(e.message, 'err'); await load(); }
  }
  async function drop(m) { try { await api(`/api/models/${m.id}`, { method: 'DELETE' }); toast('Removed from the list (files stay in the Hugging Face cache)'); await load(); } catch (e) { toast(e.message, 'err'); } }

  async function find() {
    clear(results).append(h('div', { class: 'tiny' }, 'Searching…'));
    try {
      const r = await api(`/api/models/search?q=${encodeURIComponent(search.value)}`);
      clear(results);
      if (!r.results.length) results.append(h('div', { class: 'tiny' }, 'No Stable Diffusion 1.x/2.x diffusers models found. SDXL, FLUX and SD3 models are hidden: they do not fit this engine.'));
      r.results.forEach((x) => results.append(h('div', { class: 'row mres' }, h('span', { class: 'mono' }, x.repo), h('span', { class: 'tiny' }, `${(x.downloads || 0).toLocaleString()} downloads`),
        h('button', { class: 'btn sm', onclick: () => { repo.value = x.repo; repo.scrollIntoView({ block: 'center' }); } }, 'Use'))));
    } catch (e) { clear(results).append(h('div', { class: 'tiny' }, e.message)); }
  }
  async function add() {
    try {
      const r = await api('/api/models/add', { method: 'POST', body: { repo: repo.value.trim(), name: nm.value, steps: +steps.value, guidance: +cfg.value, scheduler: sched.value, lora_repo: loraRepo.value.trim(), lora_weight: loraFile.value.trim() } });
      toast(`${r.model.name} added`); repo.value = ''; await load();
    } catch (e) { toast(e.message, 'err'); }
  }
  search.addEventListener('keydown', (e) => { if (e.key === 'Enter') find(); });

  modal(h('div', { class: 'modelmodal' },
    h('h2', {}, 'Image model'),
    h('div', { class: 'hint' }, 'All models here are Stable Diffusion 1.x/2.x few-step models that fit in about the same VRAM as SD-Turbo. If one fails to load, the studio switches back to SD-Turbo automatically.'),
    state, list,
    h('div', { class: 'sectionh' }, 'Video model'),
    h('div', { class: 'hint' }, 'The motion model that brings shots to life and repaints transitions. While it runs, the image model steps aside so both fit in the same VRAM.'), vlist,
    h('div', { class: 'sectionh' }, 'Add from Hugging Face'),
    h('div', { class: 'row' }, search, h('button', { class: 'btn', onclick: find }, icon('search'), 'Search')), results,
    h('div', { class: 'addgrid' }, field('Repo', repo), field('Name', nm), field('Steps', steps), field('Guidance', cfg), field('Sampler', sched), field('LoRA repo', loraRepo), field('LoRA file', loraFile)),
    h('div', { class: 'row' }, h('button', { class: 'btn primary', onclick: add }, icon('plus'), 'Add model'),
      h('span', { class: 'tiny' }, 'Few-step models (LCM, Turbo, Hyper) need 1-8 steps and guidance 0-2. A normal checkpoint needs a few-step LoRA.'))), true);
  await load();
}
