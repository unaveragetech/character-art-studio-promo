// Onboarding: guided tour, searchable guide, shortcut sheet.
import { S, h, $, icon, clear, actions, modal, toast } from './core.js';

const byText = (sel, text, up) => {
  const el = [...document.querySelectorAll(sel)].find((e) => e.textContent.trim().toLowerCase().startsWith(text.toLowerCase()));
  return el && up ? el.closest(up) : el;
};

// ----------------------------------------------------------------------------- tour
const STEPS = [
  { view: 'create', title: 'Welcome to Character Art Studio', text: 'A local studio built around SD-Turbo: it renders an image in a fraction of a second, so you can explore freely. This 2-minute tour covers the four areas — Create, Edit, Gallery and Storyboard. You can replay it any time from the ? button.' },
  { view: 'create', find: () => $('#v-create .promptbox'), title: 'Describe what you want', text: 'Type a prompt. Put the subject first — the model reads about 75 tokens and weights early words more. Wrap a word in (parentheses:1.3) to emphasise it, [brackets] to soften it, and use {red|blue|gold} to let the studio pick one per image.' },
  { view: 'create', find: () => byText('#v-create .acc header', 'Styles', '.acc'), title: 'Stack styles and modifiers', text: 'Click chips to add a medium, lighting, camera or mood. Each active style has its own weight slider — lower to soften, higher to push. Hover a chip to read the exact text it adds.' },
  { view: 'create', find: () => byText('#v-create .acc header', 'Sampling', '.acc'), title: 'Settings that matter for this model', text: 'SD-Turbo is distilled: 1–4 steps is all it needs and guidance 0 is how it was trained, so negative prompts only apply above 1. Leave these alone unless you are experimenting.' },
  { view: 'create', find: () => byText('#v-create .acc header', 'Quality loop', '.acc'), title: 'Quality loop: find and repair faces and hands', text: 'Turn it on and a local vision model locates faces and hands, re-renders each at full resolution and blends it back — with a safety check so a repair never drifts far. Under “Acceptance criteria” you can define what counts as fixed, e.g. “exactly 5 fingers”.' },
  { view: 'create', find: () => $('#v-create .dock .btn.primary'), title: 'Generate', text: 'Press this or Ctrl+Enter. Batches stream in live; the strip underneath keeps the session. Hover the canvas for actions: favourite, Edit, Repair, reuse settings, copy prompt.' },
  { view: 'edit', find: () => $('#v-edit .tooltabs'), title: 'Edit: change any image', text: 'Paint a mask and describe what should appear (or add it as a cut-out sticker), extend the canvas (outpaint), upscale to 4096 px, make variations, grade colour with a live preview, or crop. Every result is a new image, so nothing is ever overwritten.' },
  { view: 'gallery', find: () => $('#v-gallery .gtools'), title: 'Gallery', text: 'Everything you make is saved with its settings. Search, filter, favourite, tag, and multi-select to compose contact sheets, comic pages or GIFs. Open an image to see its quality report, compare before/after, or reuse its exact settings.' },
  { view: 'story', find: () => byText('#v-story .acc header', 'Scene', '.acc'), title: 'Storyboard: a scene → a sequence', text: 'Describe a scene and press “Plan shots”. A local language model writes a story bible (cast, props, setting) and one beat per shot. Edit anything — the prompts, the cast descriptions, the order.' },
  { view: 'story', find: () => byText('#v-story .acc header', 'Cast', '.acc'), title: 'Cast keeps characters consistent', text: 'Each element gets one fixed description and one canonical look. “Design look” makes three candidates — click your favourite. Every shot that includes the element then references that image at every denoising step.' },
  { view: 'story', find: () => $('#v-story .dock .btn.primary'), title: 'Generate the story', text: 'This designs missing looks, renders keyframes, creates transitions between them and exports a GIF, MP4, storyboard sheet and filmstrip. Use the icons on each shot to re-roll it or adjust its transition.' },
  { view: 'create', title: 'You are set', text: 'Tip: on the Storyboard page, “Load demo” fills in a ready-made story so you can press Generate and see the whole pipeline. Press ? any time for the guide and shortcuts.' },
];

let tourEl = null;
export function startTour() {
  endTour();
  let i = 0;
  const ring = h('div', { class: 'tourring' });
  const card = h('div', { class: 'card tourcard' });
  tourEl = h('div', { class: 'tour' }, ring, card);
  document.body.append(tourEl);
  const show = () => {
    const st = STEPS[i];
    actions.goto(st.view);
    setTimeout(() => {
      const t = st.find && st.find();
      if (t) { t.scrollIntoView({ block: 'center', behavior: 'instant' }); }
      const r = t ? t.getBoundingClientRect() : null;
      ring.style.display = r ? 'block' : 'none';
      tourEl.classList.toggle('dim', !r);
      if (r) Object.assign(ring.style, { left: `${r.left - 6}px`, top: `${r.top - 6}px`, width: `${r.width + 12}px`, height: `${r.height + 12}px` });
      clear(card).append(
        h('div', { class: 'tourstep' }, `Step ${i + 1} of ${STEPS.length}`),
        h('h3', {}, st.title), h('p', {}, st.text),
        h('div', { class: 'tourdots' }, STEPS.map((_, k) => h('i', { class: k === i ? 'on' : '' }))),
        h('div', { class: 'row' },
          h('button', { class: 'btn ghost', onclick: endTour }, i === STEPS.length - 1 ? 'Close' : 'Skip'), h('span', { style: { flex: 1 } }),
          i > 0 ? h('button', { class: 'btn', onclick: () => { i--; show(); } }, 'Back') : null,
          i < STEPS.length - 1 ? h('button', { class: 'btn primary', onclick: () => { i++; show(); } }, 'Next') : h('button', { class: 'btn primary', onclick: endTour }, 'Start creating')));
      // place the card beside the target, clamped to the viewport
      const cw = 360, ch = card.offsetHeight || 220, vw = innerWidth, vh = innerHeight;
      let x = vw / 2 - cw / 2, y = vh / 2 - ch / 2;
      if (r) {
        x = r.right + 24 + cw < vw ? r.right + 24 : r.left - cw - 24 > 0 ? r.left - cw - 24 : Math.max(16, Math.min(vw - cw - 16, r.left));
        y = r.right + 24 + cw < vw || r.left - cw - 24 > 0 ? Math.max(16, Math.min(vh - ch - 16, r.top)) : Math.min(vh - ch - 16, r.bottom + 20);
      }
      Object.assign(card.style, { left: `${x}px`, top: `${y}px`, width: `${cw}px` });
    }, 140);
  };
  window.addEventListener('keydown', tourKeys);
  show();
  function tourKeys(e) {
    if (!tourEl) return window.removeEventListener('keydown', tourKeys);
    if (e.key === 'ArrowRight' && i < STEPS.length - 1) { i++; show(); } else if (e.key === 'ArrowLeft' && i > 0) { i--; show(); } else if (e.key === 'Escape') endTour();
  }
}
export function endTour() {
  if (tourEl) { tourEl.remove(); tourEl = null; try { localStorage.setItem('cas.tour', '1'); } catch { /* ignore */ } }
}
export const tourSeen = () => { try { return localStorage.getItem('cas.tour') === '1'; } catch { return true; } };

// ----------------------------------------------------------------------------- guide
const k = (t) => h('kbd', {}, t);
const code = (t) => h('code', {}, t);
const GUIDE = [
  ['Quick start', [
    h('p', {}, 'Create → write a prompt, add a couple of styles, press ', k('Ctrl'), '+', k('Enter'), '. Open any result for details, favourite it, or send it to Edit.'),
    h('p', {}, 'Storyboard → “Load demo” fills in a complete story. Press Generate storyboard and watch the cast looks, keyframes, transitions and exports appear.'),
    h('p', {}, 'Everything is saved under ', code('library/'), ' next to the app, with the settings embedded in each PNG.'),
  ]],
  ['Writing prompts', [
    h('table', { class: 'ref' }, h('tbody', {},
      [['(sharp eyes:1.3)', 'emphasise — weights above 1 push, below 1 soften'], ['[background clutter]', 'de-emphasise (×0.9)'], ['{red|blue|gold} dragon', 'random choice per image'],
       ['Prompt matrix (Batch)', 'turns every {a|b} group into all combinations'], ['@Name (Storyboard)', 'inserts that cast member’s fixed description'],
       ['Order', 'subject first, then action, setting, light, medium'], ['Length', 'about 75 tokens are read; the counter turns amber past that']].map(([a, b]) => h('tr', {}, h('td', {}, code(a)), h('td', {}, b))))),
  ]],
  ['This model (SD-Turbo)', [
    h('ul', {}, h('li', {}, 'Distilled for 1–4 steps. 2 is the sweet spot; more steps rarely help.'),
      h('li', {}, 'Trained at guidance 0. Negative prompts only work above 1, and above ~1.5 colours burn.'),
      h('li', {}, 'Native 512 px. Other sizes work, but extreme aspect ratios can duplicate subjects — use Extend or Upscale in the Edit view instead.'),
      h('li', {}, 'Image-to-image needs steps × strength ≥ 1; the studio raises steps automatically.')),
  ]],
  ['Quality loop & criteria', [
    h('p', {}, 'A vision model (any vision-capable model in Ollama; qwen3-vl is auto-picked) finds faces, hands and feet. Each region is re-rendered at full resolution, colour-matched and blended back. A structure check rejects repairs that drift too far.'),
    h('p', {}, h('b', {}, 'Acceptance criteria '), 'let you define what “fixed” means: count rules (“fingers: 5”, “eyes: 2”) and yes/no questions. A result only counts when two views agree. Unclear answers are “unsure”, never a pass.'),
    h('ul', {}, h('li', {}, 'Only fix failing: leaves already-good regions untouched (fastest, safest).'), h('li', {}, 'Polish all: re-renders every region but keeps a result only if it still meets your rules.'),
      h('li', {}, 'Careful mode and criteria use the reasoning vision model: expect 30–90 s per region. The time budget bounds it.')),
    h('p', { class: 'tiny' }, 'Honest limits: the small vision model locates well but judges unreliably; hidden fingers legitimately give 4, so use “4–5 fingers” when hands hold things.'),
  ]],
  ['Storyboard workflow', [
    h('ol', {}, h('li', {}, 'Plan shots (language model) or add shots by hand.'), h('li', {}, 'Review the cast descriptions — they are the single source of truth.'),
      h('li', {}, 'Design looks and click the candidate you like.'), h('li', {}, 'Generate: keyframes use reference attention so cast members stay recognisable.'),
      h('li', {}, 'Tune transitions per pair (gear icon): camera + flow (the default: tracks the camera move between shots), morph, blend, or an effect like wipe/zoom/dip.'), h('li', {}, 'Add camera motion and smoothing in Output, then Re-export.')),
  ]],
  ['Edit tools', [
    h('ul', {}, h('li', {}, h('b', {}, 'Paint: '), 'Change area repaints what is there (creativity ≥ 0.9 paints new content that blends in; lower reworks it). Add as sticker is the reliable way to ADD something: it generates the object separately, cuts it out, and places it in the painted area with matched colours and a shadow.'),
      h('li', {}, h('b', {}, 'Extend: '), 'outpaints new canvas that continues the scene; originals are never changed.'),
      h('li', {}, h('b', {}, 'Upscale: '), 'up to 4096 px with tiled detail refinement and seamless blending.'),
      h('li', {}, h('b', {}, 'Variants / Adjust / Crop: '), 'explore, grade with live preview, rotate/crop/resize.')),
  ]],
  ['Game assets & AI agents', [
    h('p', {}, 'The studio ships an MCP server (', code('studio_mcp.py'), ') so another AI agent can make game assets with it: consistent characters, sprites, icons, tileable textures, VFX sheets, head/bust/body crops, animations and atlases.'),
    h('p', {}, 'Register it in Claude Code with ', code('claude mcp add art-studio -- python studio_mcp.py'), '. Everything the agent makes appears in the Gallery under “Game assets”, linked to its source.'),
    h('p', { class: 'tiny' }, 'The agent’s first call should be help(). Exports go to library/exports (or STUDIO_EXPORT_DIR).'),
  ]],
  ['Troubleshooting', [
    h('ul', {}, h('li', {}, h('b', {}, 'First image is slow: '), 'the model warms up once per launch (~20 s).'),
      h('li', {}, h('b', {}, 'Quality loop says no vision model: '), 'start Ollama and pull a vision model (e.g. ', code('ollama pull qwen3-vl:4b'), ').'),
      h('li', {}, h('b', {}, 'Out of memory: '), 'lower the size, hires scale, or close other GPU apps.'),
      h('li', {}, h('b', {}, 'Continuity ignored: '), 'reference attention needs an Euler sampler (selected automatically) and each shot must list its cast members.')),
  ]],
];

const SHORTCUTS = [
  ['Ctrl + Enter', 'Generate (Create)'], ['Esc', 'Close dialogs, lightbox, tour'], ['← →', 'Previous / next image in the lightbox, tour step'],
  ['[  ]', 'Brush smaller / larger (Edit › Paint)'], ['E', 'Toggle eraser (Edit › Paint)'], ['Ctrl + Z', 'Undo brush stroke'],
  ['Alt + 1…4', 'Switch view: Create, Gallery, Edit, Storyboard'], ['?', 'Open this guide'], ['Ctrl / Shift + click', 'Multi-select in the gallery'],
];

export function openGuide(tab = 0) {
  const body = h('div', { class: 'guidebody' });
  const nav = h('div', { class: 'guidenav' });
  const draw = (n) => {
    clear(nav); clear(body);
    [...GUIDE.map(([t]) => t), 'Shortcuts'].forEach((t, i) => nav.append(h('button', { class: i === n ? 'on' : '', onclick: () => draw(i) }, t)));
    if (n < GUIDE.length) body.append(h('h2', {}, GUIDE[n][0]), ...GUIDE[n][1]);
    else body.append(h('h2', {}, 'Keyboard shortcuts'), h('table', { class: 'ref' }, h('tbody', {}, SHORTCUTS.map(([a, b]) => h('tr', {}, h('td', {}, k(a)), h('td', {}, b))))));
  };
  draw(tab);
  const m = modal(h('div', { class: 'guide' }, nav, h('div', { class: 'guidemain' }, body,
    h('div', { class: 'foot' }, h('button', { class: 'btn', onclick: () => { m.close(); startTour(); } }, icon('play'), 'Replay the tour'),
      h('button', { class: 'btn', onclick: () => { m.close(); actions.goto('story'); actions.demoStory && actions.demoStory(); } }, icon('film'), 'Load demo storyboard')))), true);
}

export function initHelp() {
  window.addEventListener('keydown', (e) => {
    if (/input|textarea|select/i.test(e.target.tagName)) return;
    if (e.key === '?') { e.preventDefault(); document.querySelector('.guide') ? document.querySelectorAll('.overlay').forEach((o) => o.remove()) : openGuide(); }
    if (e.altKey && '1234'.includes(e.key)) { e.preventDefault(); actions.goto(['create', 'gallery', 'edit', 'story'][+e.key - 1]); }
  });
}
