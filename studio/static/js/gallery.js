import {
  S, h, icon, api, bus, clear, toast, field, slider, seg, toggle, modal, thumbUrl, openLightbox,
} from './core.js';

const KINDS = [['', 'All'], ['image', 'Images'], ['asset', 'Game assets'], ['keyframe,frame,cast', 'Storyboard'], ['sheet', 'Sheets'], ['raw', 'Originals'], ['anim', 'Animations'], ['audio', 'Voices']];

export function initGallery(root) {
  const F = { q: '', kind: '', fav: false, sort: 'new', size: 230, tag: '' };
  let items = [], total = 0, dirty = true;
  const sel = new Map();          // id -> rec (insertion order = selection order)
  let busy = false;

  const search = h('input', { type: 'search', placeholder: 'Search prompts, tags…', oninput: () => { F.q = search.value; debounced(); } });
  let t; const debounced = () => { clearTimeout(t); t = setTimeout(() => load(true), 250); };
  const kindChips = h('div', { class: 'chips' });
  const tagChips = h('div', { class: 'chips' });
  const sortSel = h('select', { style: { width: '140px' }, onchange: () => { F.sort = sortSel.value; load(true); } },
    [['new', 'Newest'], ['old', 'Oldest'], ['rating', 'Top rated']].map(([v, l]) => h('option', { value: v }, l)));
  const sizeS = slider({ min: 140, max: 400, step: 10, value: F.size, fmt: () => '', onInput: (v) => { F.size = v; grid.style.setProperty('--sz', `${v}px`); } });
  sizeS.style.width = '120px';
  const count = h('span', { class: 'tiny', style: { marginLeft: 'auto' } });
  const drawChips = () => {
    clear(kindChips);
    KINDS.forEach(([v, l]) => kindChips.append(h('span', { class: `chip ${F.kind === v && !F.fav ? 'on' : ''}`, onclick: () => { F.kind = v; F.fav = false; drawChips(); load(true); } }, l)));
    kindChips.append(h('span', { class: `chip ${F.fav ? 'on' : ''}`, onclick: () => { F.fav = !F.fav; if (F.fav) F.kind = ''; drawChips(); load(true); } }, '★ Favorites'));
  };
  const drawTags = async () => {
    const tags = await api('/api/tags');
    clear(tagChips);
    Object.entries(tags).sort((a, b) => b[1] - a[1]).slice(0, 12).forEach(([tg, n]) => tagChips.append(h('span', { class: `chip ${F.tag === tg ? 'on' : ''}`, onclick: () => { F.tag = F.tag === tg ? '' : tg; drawTags(); load(true); } }, `#${tg} ${n}`)));
  };

  const tools = h('div', { class: 'gtools' }, h('div', { class: 'search' }, icon('search'), search), kindChips, sortSel, h('div', { class: 'row', style: { gap: 6 } }, icon('image', 'tiny'), sizeS), count);
  const grid = h('div', { class: 'gridwrap' });
  const more = h('button', { class: 'btn loadmore', onclick: () => load(false) }, 'Load more');
  const scroller = h('div', { class: 'gscroll' }, tagChips, h('div', { style: { height: '12px' } }), grid, more);
  const selbar = h('div', { class: 'card selbar' });
  root.append(tools, scroller, selbar);

  async function load(reset) {
    if (busy) return; busy = true;
    const offset = reset ? 0 : items.length;
    const q = new URLSearchParams({ q: F.q, kind: F.kind, fav: F.fav, sort: F.sort, tag: F.tag, limit: 96, offset });
    const r = await api(`/api/images?${q}`);
    items = reset ? r.items : items.concat(r.items); total = r.total;
    dirty = false; busy = false;
    draw();
  }

  function tile(r, i) {
    const el = h('div', { class: `tile ${r.fav ? 'fav' : ''} ${sel.has(r.id) ? 'selected' : ''} ${r.w / r.h > 2.2 || r.h / r.w > 2.2 ? 'wide' : ''}`, style: { animationDelay: `${Math.min(i % 24, 12) * 18}ms` } },
      h('img', { src: thumbUrl(r.id), loading: 'lazy', draggable: false }),
      h('div', { class: 'tl' },
        h('div', { class: 'cb', onclick: (e) => { e.stopPropagation(); pick(r, el); } }, icon('check')),
        h('div', { class: 'fv', onclick: async (e) => { e.stopPropagation(); r.fav = !r.fav; await api(`/api/images/${r.id}`, { method: 'PATCH', body: { fav: r.fav } }); el.classList.toggle('fav', r.fav); } }, icon('star'))),
      h('div', { class: 'ov' }, h('p', {}, r.prompt)),
      r.kind !== 'image' ? h('span', { class: 'kind' }, r.kind === 'anim' ? (r.params.format || 'anim') : r.kind) : null);
    el.addEventListener('click', (e) => {
      if (sel.size || e.ctrlKey || e.shiftKey) return pick(r, el);
      if (r.kind === 'audio') { if (window._tileAudio) window._tileAudio.pause(); window._tileAudio = new Audio(`/lib/images/${r.file}`); window._tileAudio.play(); return undefined; }
      return openLightbox(items.slice(), items.indexOf(r), { onChange: () => draw(), onDelete: (d) => { items = items.filter((x) => x.id !== d.id); total--; sel.delete(d.id); draw(); } });
    });
    return el;
  }
  function pick(r, el) {
    if (sel.has(r.id)) sel.delete(r.id); else sel.set(r.id, r);
    el.classList.toggle('selected', sel.has(r.id)); drawSel();
  }
  function draw() {
    clear(grid);
    items.forEach((r, i) => grid.append(tile(r, i)));
    if (!items.length) grid.append(h('div', { class: 'empty', style: { gridColumn: '1/-1', margin: '80px auto' } }, h('h2', {}, 'Nothing here yet'), 'Generate some images or change the filters.'));
    more.style.display = items.length < total ? '' : 'none';
    count.textContent = `${total} item${total === 1 ? '' : 's'}`;
    drawSel();
  }
  function drawSel() {
    selbar.classList.toggle('on', sel.size > 0);
    clear(selbar);
    const ids = [...sel.keys()];
    selbar.append(
      h('span', { class: 'count' }, `${sel.size} selected`),
      h('button', { class: 'btn sm', onclick: () => { items.forEach((r) => sel.set(r.id, r)); draw(); } }, 'All'),
      h('button', { class: 'btn primary sm', onclick: () => composeModal(ids) }, icon('layers'), 'Compose'),
      h('button', { class: 'btn sm', onclick: async () => { await api('/api/images/bulk', { method: 'POST', body: { ids, action: 'fav', value: true } }); items.forEach((r) => sel.has(r.id) && (r.fav = true)); toast('Favorited'); draw(); } }, icon('star'), 'Favorite'),
      h('button', { class: 'btn sm', onclick: async () => { const tg = prompt('Tag to add to selected images:'); if (!tg) return; await api('/api/images/bulk', { method: 'POST', body: { ids, action: 'tag', value: tg.trim() } }); toast('Tagged'); drawTags(); load(true); } }, icon('tag'), 'Tag'),
      h('button', { class: 'btn sm danger', onclick: async () => { if (!confirm(`Move ${ids.length} image(s) to trash?`)) return; await api('/api/images/bulk', { method: 'POST', body: { ids, action: 'delete' } }); sel.clear(); load(true); } }, icon('trash')),
      h('button', { class: 'btn sm ghost', onclick: () => { sel.clear(); draw(); } }, icon('x')));
  }

  function composeModal(ids) {
    const o = { kind: 'sheet', layout: 'grid', cols: Math.min(4, ids.length), cell: 384, gutter: 16, border: 0, radius: 0, captions: false, bg: '#0e0e14', title: '', fps: 8 };
    const body = h('div', { class: 'stack' });
    const draw2 = () => {
      clear(body);
      body.append(seg([['sheet', 'Sheet / contact print'], ['gif', 'Animated GIF']], o.kind, (v) => { o.kind = v; draw2(); }));
      if (o.kind === 'gif') {
        body.append(slider({ label: 'Frames per second', min: 1, max: 30, value: o.fps, onInput: (v) => (o.fps = v) }),
          h('div', { class: 'hint' }, `Plays the ${ids.length} selected images in selection order.`));
      } else {
        const sel2 = h('select', { onchange: () => { o.layout = sel2.value; } }, [['grid', 'Grid'], ['filmstrip', 'Filmstrip (row)'], ['column', 'Column'], ['comic', 'Comic page'], ['sprite', 'Sprite sheet (no gaps)']].map(([v, l]) => h('option', { value: v, selected: v === o.layout }, l)));
        const bg = h('input', { type: 'color', value: o.bg, oninput: () => { o.bg = bg.value; }, style: { height: '36px', padding: '2px' } });
        const title = h('input', { type: 'text', placeholder: 'Optional title', oninput: () => { o.title = title.value; } });
        body.append(field('Layout', sel2),
          h('div', { class: 'grid2' }, slider({ label: 'Columns', min: 1, max: 12, value: o.cols, onInput: (v) => (o.cols = v) }), slider({ label: 'Cell size', min: 128, max: 768, step: 32, value: o.cell, fmt: (v) => `${v}px`, onInput: (v) => (o.cell = v) })),
          h('div', { class: 'grid2' }, slider({ label: 'Gutter', min: 0, max: 48, value: o.gutter, fmt: (v) => `${v}px`, onInput: (v) => (o.gutter = v) }), slider({ label: 'Border', min: 0, max: 12, value: o.border, fmt: (v) => `${v}px`, onInput: (v) => (o.border = v) })),
          slider({ label: 'Corner radius', min: 0, max: 40, value: o.radius, fmt: (v) => `${v}px`, onInput: (v) => (o.radius = v) }),
          h('div', { class: 'grid2' }, field('Background', bg), field('Title', title)),
          toggle('Prompt captions', o.captions, (v) => (o.captions = v)));
      }
    };
    draw2();
    const m = modal(h('div', {}, h('h2', {}, `Compose ${ids.length} image${ids.length > 1 ? 's' : ''}`), body,
      h('div', { class: 'foot' }, h('button', { class: 'btn', onclick: () => m.close() }, 'Cancel'),
        h('button', { class: 'btn primary', onclick: async (e) => {
          e.currentTarget.disabled = true;
          try { const rec = await api('/api/compose', { method: 'POST', body: { ids, ...o } }); m.close(); sel.clear(); await load(true); openLightbox([rec], 0); }
          catch (err) { toast(err.message, 'err'); e.currentTarget.disabled = false; }
        } }, icon('layers'), 'Create'))));
  }

  const refresh = () => { if (root.classList.contains('active')) { load(true); drawTags(); } else dirty = true; };
  bus.on('job', (ev) => { if (['done', 'cancelled'].includes(ev.job.state)) refresh(); });
  drawChips(); drawTags();
  return { show: () => { if (dirty) { load(true); drawTags(); } }, refresh };
}
