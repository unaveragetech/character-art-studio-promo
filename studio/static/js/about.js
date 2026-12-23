// About screen: the attribution the SDUC licence requires applications to show (section 5.1).
import { h, modal } from './core.js';

export function openAbout() {
  const link = (href, text) => h('a', { href, target: '_blank', rel: 'noopener', style: { color: 'inherit', textDecoration: 'underline' } }, text);
  const ov = modal(h('div', {},
    h('h2', {}, 'About Character Art Studio'),
    h('p', {}, 'Credit: ', h('b', {}, 'Tcoder-beelzebub'), ' and ', h('b', {}, 'The Infi Dev Team'), '.'),
    h('p', {}, 'Licensed under the SDUC License v1.1 (LicenseRef-SDUC-1.1), a source-available licence with conditions on commercial use. ',
      'Copyright © 2024–2026 Jesse Winghart and The Infi Dev Team. Provided "as is", without warranty.'),
    h('p', {}, 'Bundled models and libraries, including the vork renderer, keep their own licences.'),
    h('p', {}, link('/static/legal/LICENSE.txt', 'Full licence'), ' · ', link('/static/legal/NOTICE.txt', 'Third-party notices'), ' · ',
      link('https://github.com/unaveragetech/character-art-studio-promo', 'Source code')),
    h('div', { class: 'foot' }, h('button', { class: 'btn sm', onclick: () => ov.close() }, 'Close'))));
}
