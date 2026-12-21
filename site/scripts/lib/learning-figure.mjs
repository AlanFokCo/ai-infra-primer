// Build-time, static-first learning figure emitter.
// Every state is rendered for desktop and mobile; the client only toggles this HTML.
const KINDS = new Set(['stepper', 'parameters']);
const LAYOUTS = ['desktop', 'mobile'];
const SMIL_ELEMENT = /<\s*(animate|animateMotion|animateTransform|set)(?=[\s/>])/i;

const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[char]));

// Injective, CSS/URL-safe token: every Unicode code point is explicit.
const domToken = (value) => [...String(value)].map((char) => char.codePointAt(0).toString(16)).join('-');

function namespaceSvgIds(svg, prefix) {
  const ids = new Map();
  for (const match of svg.matchAll(/\bid=(["'])([^"']+)\1/g)) {
    const original = match[2];
    if (ids.has(original)) throw new Error(`duplicate DOM id in learning SVG: ${original}`);
    ids.set(original, `${prefix}-${domToken(original)}`);
  }
  let out = svg.replace(/\bid=(["'])([^"']+)\1/g, (whole, quote, original) => `id=${quote}${ids.get(original)}${quote}`);
  out = out.replace(/url\(\s*(["']?)#([^)'"\s]+)\1\s*\)/g, (whole, quote, original) => {
    const replacement = ids.get(original);
    return replacement ? `url(${quote}#${replacement}${quote})` : whole;
  });
  out = out.replace(/\b((?:xlink:)?href)=(["'])#([^"']+)\2/g, (whole, attr, quote, original) => {
    const replacement = ids.get(original);
    return replacement ? `${attr}=${quote}#${replacement}${quote}` : whole;
  });
  out = out.replace(/\b(aria-labelledby|aria-describedby)=(["'])([^"']+)\2/g, (whole, attr, quote, value) => {
    const replaced = value.split(/\s+/).map((id) => ids.get(id) ?? id).join(' ');
    return `${attr}=${quote}${replaced}${quote}`;
  });
  return out;
}

function validateStates(learning) {
  if (!learning || !KINDS.has(learning.kind)) throw new Error('learning.kind must be stepper or parameters');
  if (typeof learning.initial !== 'string' || !learning.initial) throw new Error('learning.initial must be a non-empty string');
  if (typeof learning.states !== 'function' || typeof learning.compute !== 'function') {
    throw new Error('learning.states and learning.compute must be functions');
  }
  const states = learning.states();
  if (!Array.isArray(states) || states.length === 0) throw new Error('learning.states() must return a non-empty array');
  const seen = new Set();
  for (const state of states) {
    if (!state || typeof state.id !== 'string' || !state.id) throw new Error('learning state id must be a non-empty string');
    if (seen.has(state.id)) throw new Error(`duplicate state id: ${state.id}`);
    seen.add(state.id);
    if (typeof state.label !== 'string' || typeof state.summary !== 'string') {
      throw new Error(`learning state ${state.id} requires label and summary strings`);
    }
    if (!Array.isArray(state.values) || state.values.some((pair) => !Array.isArray(pair) || pair.length !== 2 || pair.some((value) => typeof value !== 'string'))) {
      throw new Error(`learning state ${state.id} values must be Array<[string,string]>`);
    }
  }
  if (!seen.has(learning.initial)) throw new Error(`unknown initial learning state: ${learning.initial}`);
  return states;
}

function serializedSpec(figure, states) {
  const serialized = states.map((state) => {
    const data = figure.learning.compute(state.id);
    if (!data || typeof data !== 'object' || Array.isArray(data)) {
      throw new Error(`learning.compute(${state.id}) must return an object`);
    }
    return {
      id: state.id,
      label: state.label,
      summary: state.summary,
      values: state.values,
      data,
    };
  });
  return JSON.stringify({
    version: 1,
    kind: figure.learning.kind,
    initial: figure.learning.initial,
    states: serialized,
  }).replace(/</g, '\\u003c').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');
}

function controls(kind, states, initialIndex) {
  const buttons = kind === 'stepper'
    ? [
        '<button type="button" data-learning-action="previous">上一步</button>',
        '<button type="button" data-learning-action="next">下一步</button>',
        '<button type="button" data-learning-action="play" aria-pressed="false">播放</button>',
      ]
    : [];
  buttons.push('<button type="button" data-learning-action="reset">回到默认</button>');
  const rangeLabel = kind === 'stepper' ? '学习步骤' : '离散参数档位';
  return [
    '<div class="fig-learning-controls" data-learning-controls hidden>',
    `<div class="fig-learning-buttons">${buttons.join('')}</div>`,
    `<label class="fig-learning-range"><span>${rangeLabel}</span>`,
    `<input type="range" data-learning-range aria-label="${rangeLabel}" min="0" max="${states.length - 1}" step="1" value="${initialIndex}" aria-valuetext="${escapeHtml(states[initialIndex].label)}">`,
    '</label>',
    `<output data-learning-output>${escapeHtml(states[initialIndex].label)}</output>`,
    '</div>',
  ].join('\n');
}

function textualEquivalents(states, kind) {
  // parameters 是离散档位而非步骤：披露标题按 kind 区分，stepper 文案保持不变。
  const title = kind === 'parameters' ? '文字档位与数值' : '文字步骤与数值';
  return [
    '<details class="fig-learning-equivalent">',
    `<summary>${title}</summary>`,
    '<div class="fig-learning-text">',
    ...states.map((state) => [
      `<section data-text-state="${escapeHtml(state.id)}">`,
      `<h3>${escapeHtml(state.label)}</h3>`,
      `<p>${escapeHtml(state.summary)}</p>`,
      '<table><tbody>',
      ...state.values.map(([name, value]) => `<tr><td>${escapeHtml(name)}</td><td>${escapeHtml(value)}</td></tr>`),
      '</tbody></table>',
      '</section>',
    ].join('\n')),
    '</div>',
    '</details>',
  ].join('\n');
}

/** Pre-render one registered learning figure and its complete non-interactive equivalent. */
export function emitLearningFigure({ figure, dataFig, recolor }) {
  if (!figure || typeof figure.svg !== 'function') throw new Error('learning figure requires svg(options)');
  if (typeof dataFig !== 'string' || !dataFig) throw new Error('learning figure dataFig must be a non-empty string');
  if (typeof recolor !== 'function') throw new Error('learning figure recolor must be a function');
  const states = validateStates(figure.learning);
  const initialIndex = states.findIndex((state) => state.id === figure.learning.initial);
  const initial = states[initialIndex];
  const panels = [];
  for (const state of states) {
    for (const layout of LAYOUTS) {
      const prefix = `lf-${domToken(dataFig)}-${domToken(state.id)}-${layout}`;
      const raw = recolor(figure.svg({ layout, state: state.id }));
      if (typeof raw !== 'string' || !raw.includes('<svg')) throw new Error(`learning figure ${state.id}/${layout} did not return SVG`);
      const smil = raw.match(SMIL_ELEMENT);
      if (smil) throw new Error(`SMIL animation <${smil[1]}> is not allowed in learning SVG (${dataFig}, ${state.id}/${layout})`);
      const svg = namespaceSvgIds(raw, prefix);
      panels.push(
        `<div class="fig-learning-state" data-state="${escapeHtml(state.id)}" data-layout="${layout}"${state.id === initial.id ? '' : ' hidden'}>${svg}</div>`,
      );
    }
  }
  const html = [
    `<figure class="fig fig-learning" data-fig="${escapeHtml(dataFig)}" data-responsive data-learning-kind="${figure.learning.kind}" data-active="${escapeHtml(initial.id)}">`,
    `<span class="fig-tag">${escapeHtml(figure.visibleTitle ?? figure.title ?? '学习图')}</span>`,
    figure.learning.question ? `<p class="fig-learning-question">${escapeHtml(figure.learning.question)}</p>` : '',
    '<div class="fig-body">',
    ...panels,
    '</div>',
    `<p class="fig-learning-summary" data-learning-summary aria-live="polite" aria-atomic="true">${escapeHtml(initial.label)}：${escapeHtml(initial.summary)}</p>`,
    controls(figure.learning.kind, states, initialIndex),
    textualEquivalents(states, figure.learning.kind),
    `<script type="application/json" data-learning-spec>${serializedSpec(figure, states)}</script>`,
    '</figure>',
  ].filter(Boolean).join('\n');

  const ids = [...html.matchAll(/\sid=(["'])([^"']+)\1/g)].map((match) => match[2]);
  if (new Set(ids).size !== ids.length) throw new Error(`duplicate DOM id in emitted learning figure: ${dataFig}`);
  return html;
}
