import {
  S, h, icon, api, bus, clear, toast, field, slider, seg, toggle, accordion, thumbUrl, fileUrl, hint,
} from './core.js';

const EMOTIONS = ['neutral', 'happy', 'excited', 'sad', 'angry', 'fearful', 'whisper', 'shout', 'tender', 'sarcastic', 'tired', 'confident', 'menacing', 'curious'];
const SLIDERS = [
  ['pitch', 'Pitch', -4, 4, .1, 'Semitones. Lower sounds bigger and older, higher sounds smaller and younger.', (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)} st`],
  ['speed', 'Pace', .75, 1.3, .01, 'How fast this character normally talks.', (v) => `${v.toFixed(2)}×`],
  ['tilt', 'Brightness', -3, 3, .1, 'Dark and warm on the left, bright and crisp on the right.', (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)} dB`],
  ['breath', 'Breathiness', 0, .3, .01, 'Airy, soft voices.', (v) => v.toFixed(2)],
  ['grit', 'Gravel', 0, .3, .01, 'Rough, growly voices (orcs, villains, veterans).', (v) => v.toFixed(2)],
  ['expressiveness', 'Expressiveness', 0, 2, .05, 'How much emotion and natural variation the voice shows. Low is flat like a robot.', (v) => v.toFixed(2)],
  ['room', 'Room', 0, .6, .01, 'Reverb: a hall or cave sounds bigger than a booth.', (v) => v.toFixed(2)],
];
const EXAMPLE = `Lyra: Please, wait! We only came for the sword.
Grukk (menacing): [pause 0.3] You dare enter my forge? *Leave*.
Grukk (angry): [shout] Thieves! Every one of you!
Lyra (sad): I am sorry... I truly am.`;

export function initVoice(root) {
  const st = { chars: [], cur: null, profile: null, voices: [], emotion: '', intensity: 1, qa: true, join: true, status: null };
  const resultsBox = h('div', { class: 'vresults' });
  const charSel = h('select', {}, h('option', { value: '' }, 'Choose a character…'));
  const newName = h('input', { type: 'text', placeholder: 'or type a new character name' });
  const descBox = h('textarea', { rows: 2, placeholder: 'who they are: "huge orc blacksmith, he" — the voice is designed from this' });
  const summary = h('div', { class: 'tiny mono', style: { minHeight: '18px' } });
  const sliders = {};
  const script = h('textarea', { class: 'vscript', rows: 9, placeholder: 'One line of dialogue, or a script:\nName (emotion): [tag] text' }, '');
  const statusBox = h('div', { class: 'tiny' });
  const emoRow = h('div', { class: 'chips' });
  const blendRow = h('div', { class: 'row', style: { gap: 8 } });
  const baseA = h('select', {}), baseB = h('select', {});
  const mixS = slider({ label: 'Voice mix', min: 0, max: 100, step: 1, value: 70, fmt: (v) => `${v}% / ${100 - v}%`, onInput: () => pushBlend(), hint: 'Blend two base voices into a new one.' });
  const genBtn = h('button', { class: 'btn primary lg', onclick: () => generate() }, icon('sparkles'), 'Generate voice lines');

  const drawEmo = () => {
    clear(emoRow);
    ['auto', ...EMOTIONS].forEach((e) => emoRow.append(h('span', { class: `chip ${((st.emotion || 'auto') === e) ? 'on' : ''}`, onclick: () => { st.emotion = e === 'auto' ? '' : e; drawEmo(); } }, e)));
  };

  const charRef = () => charSel.value || newName.value.trim();
  const refreshChars = async () => {
    st.chars = await api('/api/game/characters');
    const keep = charSel.value;
    clear(charSel).append(h('option', { value: '' }, 'Choose a character…'), ...st.chars.map((c) => h('option', { value: c.id }, c.name)));
    charSel.value = keep;
  };
  const loadProfile = async () => {
    const ref = charSel.value;
    if (!ref) { st.profile = null; summary.textContent = ''; return; }
    const r = await api(`/api/voice/profile/${ref}`);
    st.profile = r.profile;
    paint();
  };
  const paint = () => {
    const p = st.profile;
    summary.textContent = p ? (p.summary || '') : 'No voice yet — press Design voice (one is also created automatically on first use).';
    if (!p) return;
    SLIDERS.forEach(([k]) => sliders[k] && sliders[k].set(p[k] ?? (k === 'speed' || k === 'expressiveness' ? 1 : 0)));
    const b = p.blend || [];
    if (b[0]) { baseA.value = b[0][0]; mixS.set(Math.round((b[0][1] / ((b[0][1] + (b[1] ? b[1][1] : 0)) || 1)) * 100)); }
    if (b[1]) baseB.value = b[1][0];
  };
  const pushBlend = () => {
    if (!st.profile) st.profile = {};
    const w = +mixS.querySelector('input').value / 100;
    st.profile.blend = [[baseA.value, w], [baseB.value, 1 - w]];
    saveSoon();
  };
  let timer = null;
  const saveSoon = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      if (!charSel.value || !st.profile) return;
      const r = await api(`/api/voice/profile/${charSel.value}`, { method: 'PUT', body: { profile: st.profile } });
      st.profile = r.profile; summary.textContent = r.profile.summary || '';
    }, 400);
  };

  SLIDERS.forEach(([k, label, min, max, step, tip, fmt]) => {
    sliders[k] = slider({ label, min, max, step, value: k === 'speed' || k === 'expressiveness' ? 1 : 0, fmt, hint: tip, onInput: (v) => { st.profile = st.profile || {}; st.profile[k] = v; saveSoon(); } });
  });

  async function design() {
    const ref = charSel.value || newName.value.trim();
    if (!ref) return toast('Choose or name a character first', 'err');
    let id = charSel.value;
    if (!id) {                      // a brand-new voice-only character is created by the first line; here we just preview a design
      const r = await api('/api/voice/design', { method: 'POST', body: { name: ref, description: descBox.value, save: false } });
      st.profile = r.profile; paint(); return toast('Voice designed — generate a line to keep it');
    }
    const r = await api('/api/voice/design', { method: 'POST', body: { character_id: id, description: descBox.value || undefined, seed: Math.floor(Math.random() * 1e6), save: true } });
    st.profile = r.profile; paint(); toast('New voice designed');
  }

  async function generate() {
    const text = script.value.trim();
    if (!text) return toast('Write some dialogue first', 'err');
    const ref = charRef();
    const multi = text.split('\n').filter((l) => l.trim() && !l.trim().startsWith('#')).length > 1 || /^\s*[A-Za-z][\w .'-]{0,30}(\([a-z]+\))?\s*:/.test(text);
    if (!multi && !ref) return toast('Choose a character for a single line', 'err');
    genBtn.disabled = true;
    const cast = {};
    if (ref && !charSel.value && descBox.value) cast[ref] = descBox.value;
    const body = { text, character: ref || null, cast, qa: st.qa, join: st.join, auto_emotion: !st.emotion, intensity: st.intensity };
    if (st.emotion) body.emotion = st.emotion;
    try {
      const j = await api(multi ? '/api/voice/script' : '/api/voice/say', { method: 'POST', body });
      toast('Rendering voices on the CPU…');
      let v = j;
      while (!['done', 'error', 'cancelled'].includes(v.state)) {
        await new Promise((r) => setTimeout(r, 1200));
        v = await api(`/api/jobs/${j.id}`);
        statusBox.textContent = v.message;
      }
      if (v.state !== 'done') throw new Error(v.error || v.state);
      statusBox.textContent = '';
      const recs = await Promise.all(v.results.map((id) => api(`/api/images/${id}`)));
      recs.forEach((r) => resultsBox.prepend(card(r)));
      await refreshChars(); await loadProfile();
    } catch (e) { toast(e.message, 'err'); statusBox.textContent = ''; } finally { genBtn.disabled = false; }
  }

  function card(rec) {
    const p = rec.params || {};
    const qa = p.qa || {};
    const att = (qa.attempts || []).length;
    const audio = h('audio', { controls: true, src: fileUrl(rec), preload: 'none' });
    return h('div', { class: 'vcard' },
      h('img', { src: thumbUrl(rec.id), class: 'wf' }),
      h('div', { class: 'vbody' },
        h('div', { class: 'row' }, h('b', {}, p.scene ? 'Scene' : (p.character || 'Voice')), p.emotion ? h('span', { class: 'chip on' }, p.emotion) : null,
          h('span', { class: 'tiny' }, `${(p.duration || 0).toFixed(1)} s`), qa.enabled ? h('span', { class: `chip ${qa.clean ? 'on' : ''}`, title: 'Qwen3-ASR listened to this line' }, qa.clean ? `✓ heard correctly${att > 1 ? ` after ${att} tries` : ''}` : `best of ${att} tries`) : null),
        h('div', { class: 'vtext' }, p.text || ''),
        p.heard ? h('div', { class: 'tiny' }, `heard: “${p.heard}”`) : null,
        audio,
        h('div', { class: 'row' },
          h('button', { class: 'btn sm', onclick: async () => { const r = await api('/api/voice/check', { method: 'POST', body: { asset_id: rec.id } }); toast(`Heard: “${r.heard}” · word error ${(r.wer * 100 || 0).toFixed(0)}%`); } }, icon('eye'), 'Listen & check'),
          h('a', { class: 'btn sm', href: fileUrl(rec), download: `${(p.character || 'voice')}_${rec.id}.wav` }, icon('down'), 'Download'))));
  }

  // ------------------------------------------------------------------------------------------ layout
  const controls = h('div', { class: 'controls' }, h('div', { class: 'scroll' },
    hint('Pick a character (or type a new name), write what they say, press Generate. Every character gets a voice of their own, designed from their description.'),
    field('Character', charSel), field('New character name', newName), field('Description (for the voice)', descBox, 'Words like orc, elf, old, young, she, he, tiny, villain shape the voice.'),
    h('div', { class: 'row', style: { margin: '6px 0 12px' } }, h('button', { class: 'btn', onclick: () => design() }, icon('dice'), 'Design voice'), summary),
    accordion('Voice character', 'sliders', h('div', {}, ...SLIDERS.map(([k]) => sliders[k]), h('div', { class: 'f' }, h('div', { class: 'lbl' }, 'Base voices'), h('div', { class: 'row', style: { gap: 8 } }, baseA, baseB)), mixS), true),
    accordion('Delivery', 'wand', h('div', {},
      field('Emotion', emoRow, 'Auto picks it from the wording. Inside a line you can switch with [angry], pause with [pause 0.6] and stress a *word*.'),
      slider({ label: 'Emotion intensity', min: 0, max: 1.6, step: .05, value: 1, fmt: (v) => v.toFixed(2), onInput: (v) => { st.intensity = v; }, hint: 'How strongly the emotion is acted.' })), true),
    accordion('Listen & fix', 'eye', h('div', {},
      toggle('Listen & fix with Qwen3-ASR', true, (v) => { st.qa = v; }, 'A small Qwen model transcribes every line; mumbled, clipped or off-pace lines are re-rendered and the best take is kept.'),
      toggle('Join lines into one scene', true, (v) => { st.join = v; }, 'Also creates a single wav of the whole dialogue.')), false)));

  const board = h('div', { class: 'stage' },
    h('div', { class: 'sectionh' }, 'Dialogue'),
    script,
    h('div', { class: 'row', style: { margin: '10px 0' } },
      h('button', { class: 'btn', onclick: () => { script.value = EXAMPLE; } }, icon('sparkles'), 'Example script'), genBtn, statusBox),
    h('div', { class: 'sectionh' }, 'Voice lines'), resultsBox);
  root.append(controls, board);

  const boot = async () => {
    await refreshChars();
    st.status = await api('/api/voice/status');
    if (!st.status.available) { statusBox.textContent = 'Voice engine not installed — run: python setup_voice.py'; genBtn.disabled = true; return; }
    st.voices = (st.status.voices || []).filter((v) => /^[ab][fm]_/.test(v));
    [baseA, baseB].forEach((s) => st.voices.forEach((v) => s.append(h('option', { value: v }, v.replace('_', ' ')))));
    baseA.onchange = baseB.onchange = pushBlend;
    baseB.value = st.voices[1] || st.voices[0];
    drawEmo();
    const old = await api('/api/images?kind=audio&limit=12');
    old.items.reverse().forEach((r) => resultsBox.prepend(card(r)));
  };
  charSel.addEventListener('change', loadProfile);
  drawEmo(); boot();
  return { show: () => { refreshChars(); } };
}
