import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { emitLearningFigure } from '../scripts/lib/learning-figure.mjs';
import { validatePalette } from '../scripts/lib/palette-validator.mjs';
import { renderRegisteredFigure } from '../scripts/lib/figure-routing.mjs';

const identity = (svg) => svg;

export function dummyFigure(kind = 'stepper') {
  const states = [
    { id: 'start', label: '第一步', summary: '计数为一', value: 1 },
    { id: 'end', label: '第二步', summary: '计数为二', value: 2 },
  ];
  const learning = {
    kind,
    initial: 'start',
    question: '下一步计数是多少？',
    states() {
      return states.map(({ id, label, summary, value }) => ({
        id, label, summary, values: [['计数', String(value)]],
      }));
    },
    compute(stateId) {
      const state = states.find((item) => item.id === stateId);
      if (!state) throw new Error(`unknown dummy state: ${stateId}`);
      return { id: state.id, count: state.value };
    },
  };
  return {
    title: '两态学习图',
    learning,
    svg(options = {}) {
      const layout = options.layout ?? 'desktop';
      const state = options.state ?? learning.initial;
      const { count } = learning.compute(state);
      const width = layout === 'mobile' ? 320 : 640;
      return `<svg class="fig-svg" viewBox="0 0 ${width} 120" role="img" aria-label="${layout} ${state}" xmlns="http://www.w3.org/2000/svg">` +
        '<defs><linearGradient id="shared-gradient"><stop stop-color="#0071e3"/></linearGradient></defs>' +
        `<rect width="${width}" height="120" fill="url(#shared-gradient)"/>` +
        `<text x="24" y="48" font-size="12">${layout} ${state}: ${count}</text>` +
        '</svg>';
    },
  };
}

export function animatedDummyFigure(animation = '<animateMotion dur="1s" path="M 0 0 L 10 10"/>') {
  const figure = dummyFigure();
  const staticSvg = figure.svg;
  figure.svg = (options = {}) => staticSvg(options).replace(
    '</svg>',
    `<circle class="sig-flow" cx="8" cy="8" r="3">${animation}</circle></svg>`,
  );
  return figure;
}

function stateTags(html, state, layout) {
  return html.match(/<div\b[^>]*class="fig-learning-state"[^>]*>/g)
    ?.filter((tag) => tag.includes(`data-state="${state}"`) && tag.includes(`data-layout="${layout}"`)) ?? [];
}

test('svg defaults preserve desktop and learning.initial', () => {
  const figure = dummyFigure();
  assert.match(figure.svg(), /viewBox="0 0 640 120"/);
  assert.match(figure.svg(), /desktop start: 1/);
});

test('emitter pre-renders every state in both layouts with a no-JS initial state', () => {
  const figure = dummyFigure();
  const calls = [];
  const svg = figure.svg;
  figure.svg = (options) => {
    calls.push(options);
    return svg.call(figure, options);
  };
  const html = emitLearningFigure({ figure, dataFig: 'fixture/chapter#dummy', recolor: identity });
  assert.equal((html.match(/<svg\b/g) || []).length, 4);
  assert.equal(calls.length, 4);
  assert.deepEqual(new Set(calls.map((call) => call.layout)), new Set(['desktop', 'mobile']));
  assert.deepEqual(new Set(calls.map((call) => call.state)), new Set(['start', 'end']));
  for (const layout of ['desktop', 'mobile']) {
    const initial = stateTags(html, 'start', layout);
    const later = stateTags(html, 'end', layout);
    assert.equal(initial.length, 1);
    assert.equal(later.length, 1);
    assert.doesNotMatch(initial[0], /\shidden(?:\s|=|>)/);
    assert.match(later[0], /\shidden(?:\s|=|>)/);
  }
  assert.match(html, /data-responsive/);
  assert.match(html, /data-learning-controls[^>]*hidden/);
  assert.match(html, /aria-live="polite"/);
  assert.match(html, /<details class="fig-learning-equivalent"/);
  for (const text of ['第一步', '计数为一', '第二步', '计数为二']) assert.ok(html.includes(text), text);
  assert.equal((html.match(/<td>计数<\/td>/g) || []).length, 2);
  const specMatch = html.match(/<script type="application\/json" data-learning-spec>([\s\S]*?)<\/script>/);
  assert.ok(specMatch, 'serialized spec island missing');
  const spec = JSON.parse(specMatch[1]);
  assert.equal(spec.kind, 'stepper');
  assert.equal(spec.initial, 'start');
  assert.deepEqual(spec.states.map((state) => state.id), ['start', 'end']);
  assert.deepEqual(spec.states.map((state) => state.data.count), [1, 2]);
});

test('emitted live summary adds exactly one state label prefix (no duplicated prefix)', () => {
  const html = emitLearningFigure({ figure: dummyFigure(), dataFig: 'fixture#summary', recolor: identity });
  const live = html.match(/<p class="fig-learning-summary"[^>]*data-learning-summary[^>]*>([^<]*)<\/p>/);
  assert.ok(live, 'live summary missing');
  assert.equal(live[1], '第一步：计数为一');
  assert.equal(live[1].split('第一步').length - 1, 1);
  const section = html.match(/<section data-text-state="start">([\s\S]*?)<\/section>/);
  assert.ok(section, 'text state missing');
  assert.match(section[1], /<h3>第一步<\/h3>\n<p>计数为一<\/p>/);
  assert.equal((section[1].match(/第一步/g) || []).length, 1);
});

test('stepper and parameters use native discrete controls', () => {
  const stepper = emitLearningFigure({ figure: dummyFigure(), dataFig: 'fixture#stepper', recolor: identity });
  for (const action of ['previous', 'next', 'play', 'reset']) {
    assert.match(stepper, new RegExp(`<button type="button" data-learning-action="${action}"`));
  }
  assert.match(stepper, /<button type="button" data-learning-action="reset">回到默认<\/button>/);
  assert.match(stepper, /<input type="range"[^>]*min="0"[^>]*max="1"[^>]*step="1"/);

  const parameters = emitLearningFigure({ figure: dummyFigure('parameters'), dataFig: 'fixture#parameters', recolor: identity });
  assert.match(parameters, /data-learning-kind="parameters"/);
  assert.match(parameters, /<input type="range"[^>]*min="0"[^>]*max="1"[^>]*step="1"/);
  assert.match(parameters, /<button type="button" data-learning-action="reset"/);
  assert.doesNotMatch(parameters, /data-learning-action="play"/);
});

test('repeated SVG IDs are namespaced and all fragment references resolve', () => {
  const html = emitLearningFigure({ figure: dummyFigure(), dataFig: 'fixture#ids', recolor: identity });
  const ids = [...html.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1]);
  assert.equal(new Set(ids).size, ids.length);
  assert.ok(ids.length >= 4);
  assert.ok(!html.includes('url(#shared-gradient)'));
  for (const match of html.matchAll(/url\(#([^)]+)\)/g)) {
    assert.ok(ids.includes(match[1]), `unresolved url(#${match[1]})`);
  }
});

test('duplicate state IDs and duplicate IDs within one SVG fail closed', () => {
  const duplicateStates = dummyFigure();
  const originalStates = duplicateStates.learning.states;
  duplicateStates.learning.states = () => [originalStates()[0], originalStates()[0]];
  assert.throws(
    () => emitLearningFigure({ figure: duplicateStates, dataFig: 'fixture#duplicate-states', recolor: identity }),
    /duplicate state id/i,
  );

  const duplicateSvgIds = dummyFigure();
  duplicateSvgIds.svg = () => '<svg><path id="duplicate"/><path id="duplicate"/></svg>';
  assert.throws(
    () => emitLearningFigure({ figure: duplicateSvgIds, dataFig: 'fixture#duplicate-svg-ids', recolor: identity }),
    /duplicate DOM id/i,
  );
});

test('animated dummy SMIL is rejected in every learning SVG output', () => {
  const animations = [
    '<animate attributeName="opacity" values="0;1" dur="1s"/>',
    '<animateMotion dur="1s" path="M 0 0 L 10 10"/>',
    '<animateTransform attributeName="transform" type="rotate" values="0;90" dur="1s"/>',
    '<set attributeName="opacity" to="0"/>',
  ];
  for (const animation of animations) {
    assert.throws(
      () => emitLearningFigure({ figure: animatedDummyFigure(animation), dataFig: 'fixture#animated', recolor: identity }),
      /SMIL animation.*learning SVG/i,
      animation,
    );
  }
});

test('registered learning figures dispatch through the emitter with the same anchor and presentation', () => {
  const figure = { ...dummyFigure(), presentation: 'hero' };
  const calls = [];
  const svg = figure.svg;
  figure.svg = (options) => {
    calls.push(options);
    return svg.call(figure, options);
  };
  const html = renderRegisteredFigure(figure, { dataFig: 'fixture/chapter#learning', recolor: identity });
  assert.equal(calls.length, 4);
  assert.deepEqual(new Set(calls.map((call) => call.layout)), new Set(['desktop', 'mobile']));
  assert.deepEqual(new Set(calls.map((call) => call.state)), new Set(['start', 'end']));
  assert.match(html, /^<figure data-presentation="hero" class="fig fig-learning" data-fig="fixture\/chapter#learning"/);
  assert.match(html, /data-responsive/);
  assert.match(html, /data-learning-controls[^>]*hidden/);
  assert.equal((html.match(/<svg\b/g) || []).length, 4);
  assert.equal(stateTags(html, 'start', 'desktop').length, 1);
  assert.equal(stateTags(html, 'end', 'mobile').length, 1);
});

test('legacy non-learning registered figures keep the old static path', () => {
  let options = 'not-called';
  const legacy = {
    title: 'Legacy',
    svg(received) {
      options = received;
      return '<svg class="fig-svg" viewBox="0 0 640 100"></svg>';
    },
  };
  const html = renderRegisteredFigure(legacy, { dataFig: 'fixture#legacy', recolor: identity });
  assert.equal(options, undefined);
  assert.equal(html, [
    '<figure class="fig fig-sig" data-fig="fixture#legacy">',
    '<span class="fig-tag">Legacy</span>',
    '<div class="fig-body">',
    '<svg class="fig-svg" viewBox="0 0 640 100"></svg>',
    '</div>',
    '</figure>',
  ].join('\n'));
  assert.doesNotMatch(html, /fig-learning|data-learning-spec|data-responsive/);
  assert.equal((html.match(/<svg\b/g) || []).length, 1);
});

test('runtime only toggles serialized state and Chapter keeps both initializers', () => {
  const runtime = readFileSync(new URL('../src/scripts/chapter-learning.ts', import.meta.url), 'utf8');
  assert.match(runtime, /export function initLearningFigures\(\): void/);
  assert.doesNotMatch(runtime, /\.innerHTML\s*=/);
  const learningBody = runtime.slice(runtime.indexOf('export function initLearningFigures'));
  assert.doesNotMatch(learningBody, /\.svg\s*\(|\.compute\s*\(|createElementNS/);
  const chapter = readFileSync(new URL('../src/layouts/Chapter.astro', import.meta.url), 'utf8');
  assert.match(chapter, /import \{ initChapterLearning, initLearningFigures \} from '\.\.\/scripts\/chapter-learning'/);
  assert.match(chapter, /initChapterLearning\(\);\s*initLearningFigures\(\);/);
});

test('responsive learning CSS is scoped without changing legacy mobile minimum', () => {
  const css = readFileSync(new URL('../src/styles/figure.css', import.meta.url), 'utf8');
  assert.match(css, /\.fig-learning\[data-responsive\] \.fig-svg \{\s*min-width: 0;\s*width: 100%;\s*\}/);
  assert.match(css, /\.fig-svg \{ min-width: 640px; \}/);
  assert.match(css, /@media \(max-width: 40rem\)[\s\S]*data-layout="mobile"/);
});

test('project semantic pairs pass OKLab/CVD checks and a close blue pair fails', () => {
  const light = validatePalette(['#0071e3', '#a83228'], { mode: 'light', surface: '#ffffff' });
  const dark = validatePalette(['#0071e3', '#e0655a'], { mode: 'dark', surface: '#1d1d1f' });
  assert.equal(light.ok, true, JSON.stringify(light.checks));
  assert.equal(dark.ok, true, JSON.stringify(dark.checks));
  const bad = validatePalette(['#0071e3', '#0077ed'], { mode: 'light', surface: '#ffffff' });
  assert.equal(bad.ok, false);
  assert.equal(bad.checks.find((check) => check.name === 'CVD separation')?.status, 'fail');
  assert.equal(bad.checks.find((check) => check.name === 'Normal-vision floor')?.status, 'fail');
});
