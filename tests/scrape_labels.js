() => {
  const out = new Set();
  const add = (t, p = '') => {
    t = (t || '').replace(/\s+/g, ' ').replace(/\?$/, '').trim();
    if (t && t.length < 90) out.add(p + t);
  };
  document.querySelectorAll('.lbl > span:first-child').forEach((e) => add(e.childNodes[0]?.textContent));
  document.querySelectorAll('.switch > span:first-child').forEach((e) => add(e.textContent, 'toggle:'));
  document.querySelectorAll('.acc > header').forEach((h) => add([...h.childNodes].find((n) => n.nodeType === 3)?.textContent, 'panel:'));
  document.querySelectorAll('.btn, .chip, .tooltabs button, .nav, .guidenav button').forEach((b) => {
    const t = b.textContent;
    if (t && t.trim()) add(t, b.classList.contains('chip') ? 'chip:' : 'btn:');
    else if (b.title) add(b.title, 'icon:');
  });
  document.querySelectorAll('.seg button').forEach((b) => add(b.textContent, 'seg:'));
  document.querySelectorAll('select').forEach((s) => {
    const l = s.closest('label')?.querySelector('.lbl > span');
    if (l) add(l.childNodes[0].textContent, '');
    else add([...s.options].slice(0, 2).map((o) => o.textContent).join('/'), 'select:');
  });
  document.querySelectorAll('textarea,input[type=text],input[type=number],input[type=search]').forEach((i) => add(i.placeholder || i.className, 'input:'));
  return [...out];
}
