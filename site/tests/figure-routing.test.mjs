import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  validateMarkerRegistry,
  insertMarkerFigures,
  renderRegisteredFigure,
  renderAutomaticFigure,
} from '../scripts/lib/figure-routing.mjs';
import { replaceDiagrams } from '../scripts/build-content.mjs';

const chapter = { dim: 'fixture', slug: 'part/chapter' };
const makeFigure = (overrides = {}) => ({
  ...chapter,
  marker: 'exact-anchor',
  title: 'Fixture figure',
  svg: () => '<svg viewBox="0 0 10 10"><text>fixture</text></svg>',
  ...overrides,
});
const renderMarker = (figure) => `<figure data-fig="${figure.slug}#${figure.marker}">${figure.title}</figure>`;
const insert = (body, figures = [makeFigure()]) => insertMarkerFigures(body, {
  ...chapter,
  figures,
  render: renderMarker,
});

test('marker replaces exactly one source comment with its registered figure', () => {
  const output = insert('before\n<!-- fig:exact-anchor -->\nafter');
  assert.equal(output, 'before\n<figure data-fig="part/chapter#exact-anchor">Fixture figure</figure>\nafter');
  assert.equal((output.match(/Fixture figure/g) || []).length, 1);
  assert.ok(!output.includes('<!-- fig:'));
});

test('registered marker missing from its chapter fails closed', () => {
  assert.throws(() => insert('before\nafter'), /missing marker.*exact-anchor/i);
});

test('registered marker with no source chapter fails closed', () => {
  assert.throws(
    () => validateMarkerRegistry([makeFigure()], new Set()),
    /missing marker.*exact-anchor.*source chapter/i,
  );
  assert.doesNotThrow(() => validateMarkerRegistry([makeFigure()], new Set(['fixture/part/chapter'])));
});

test('source marker without a registration fails closed', () => {
  assert.throws(() => insert('<!-- fig:orphan -->', []), /orphan marker.*orphan/i);
});

test('duplicate source marker fails closed', () => {
  const body = '<!-- fig:exact-anchor -->\n<!-- fig:exact-anchor -->';
  assert.throws(() => insert(body), /duplicate marker.*exact-anchor/i);
});

test('duplicate registry marker fails closed', () => {
  assert.throws(
    () => validateMarkerRegistry([makeFigure(), makeFigure({ title: 'Duplicate' })]),
    /duplicate marker registration.*exact-anchor/i,
  );
});

test('cross-chapter registry marker conflict fails closed', () => {
  assert.throws(
    () => validateMarkerRegistry([makeFigure(), makeFigure({ slug: 'part/other-chapter' })]),
    /cross-chapter marker.*exact-anchor/i,
  );
});

test('a marker hidden inside a fence does not satisfy its registration', () => {
  const body = '```html\n<!-- fig:exact-anchor -->\n```';
  assert.throws(() => insert(body), /missing marker.*exact-anchor/i);
});

test('a marked registration cannot also emit at a legacy anchor', () => {
  assert.throws(
    () => validateMarkerRegistry([makeFigure({ replacesBlock: 0 })]),
    /conflicting anchors.*exact-anchor/i,
  );
});

test('a marker cannot duplicate another registered figure DOM anchor', () => {
  const legacy = makeFigure({
    marker: undefined,
    title: 'Shared',
    afterHeading: /^## Shared/,
  });
  assert.throws(
    () => validateMarkerRegistry([makeFigure({ marker: 'sig-Shared' }), legacy]),
    /duplicate DOM anchor.*sig-Shared/i,
  );
});

test('duplicate legacy afterHeading DOM anchors fail closed', () => {
  const legacy = makeFigure({
    marker: undefined,
    title: 'Shared legacy heading',
    afterHeading: /^## Shared/,
  });
  assert.throws(
    () => validateMarkerRegistry([legacy, { ...legacy }]),
    /duplicate DOM anchor.*sig-Shared legacy heading/i,
  );
});

test('duplicate legacy replacesBlock DOM anchors fail closed', () => {
  const legacy = makeFigure({ marker: undefined, replacesBlock: 0 });
  assert.throws(
    () => validateMarkerRegistry([legacy, { ...legacy }]),
    /duplicate DOM anchor.*block-0/i,
  );
});

test('reference presentation wraps a registered figure without changing data-fig', () => {
  const html = renderRegisteredFigure(makeFigure({ presentation: 'reference' }), {
    dataFig: 'part/chapter#exact-anchor',
    recolor: (svg) => svg,
  });
  assert.match(html, /^<details class="fig-reference" data-presentation="reference">/);
  assert.ok(!html.includes('<details open'));
  assert.equal((html.match(/data-fig="part\/chapter#exact-anchor"/g) || []).length, 1);
  assert.ok(html.includes('<svg viewBox="0 0 10 10">'));
  assert.ok(!html.includes('source-only'));
});

test('legacy registered output remains byte compatible', () => {
  const html = renderRegisteredFigure(makeFigure({ marker: undefined }), {
    dataFig: 'part/chapter#sig-Fixture figure',
    recolor: (svg) => svg,
  });
  assert.equal(html, [
    '<figure class="fig fig-sig" data-fig="part/chapter#sig-Fixture figure">',
    '<span class="fig-tag">Fixture figure</span>',
    '<div class="fig-body">',
    '<svg viewBox="0 0 10 10"><text>fixture</text></svg>',
    '</div>',
    '</figure>',
  ].join('\n'));
});

const automaticLegacy = [
  '<figure class="fig" data-fig="part/chapter#1">',
  '<span class="fig-tag">FIG 2</span>',
  '<div class="fig-body">',
  '<svg viewBox="0 0 10 10"><text>automatic</text></svg>',
  '</div>',
  '</figure>',
].join('\n');

test('automatic auto-block-1 retains DOM alias #1 and records its stable key', () => {
  const html = renderAutomaticFigure({
    ...chapter,
    blockIndex: 1,
    domAlias: '#1',
    presentation: 'support',
    html: automaticLegacy,
  });
  assert.ok(html.includes('data-fig-key="fixture/part/chapter#auto-block-1"'));
  assert.ok(html.includes('data-fig="part/chapter#1"'));
  assert.ok(html.includes('data-presentation="support"'));
});

test('reference automatic presentation preserves the emitted figure and alias', () => {
  const html = renderAutomaticFigure({
    ...chapter,
    blockIndex: 1,
    domAlias: '#1',
    presentation: 'reference',
    html: automaticLegacy,
  });
  assert.match(html, /^<details class="fig-reference" data-presentation="reference">/);
  assert.ok(html.includes('data-fig-key="fixture/part/chapter#auto-block-1"'));
  assert.ok(html.includes('data-fig="part/chapter#1"'));
  assert.ok(html.includes('<svg viewBox="0 0 10 10">'));
});

test('legacy automatic output remains byte compatible', () => {
  const html = renderAutomaticFigure({
    ...chapter,
    blockIndex: 1,
    domAlias: '#1',
    presentation: undefined,
    html: automaticLegacy,
  });
  assert.equal(html, automaticLegacy);
});

test('automatic source block indexes map to DOM aliases while language fences stay verbatim', () => {
  const body = [
    '```text',
    'leave $x$ and <!-- fig:not-a-marker --> untouched',
    '```',
    '',
    '```',
    'a ──► b',
    '```',
    '',
    '```',
    'c ──► d',
    '```',
  ].join('\n');
  const output = replaceDiagrams(body, 'fixture', 'part/chapter', new Map());
  assert.ok(output.includes('```text\nleave $x$ and <!-- fig:not-a-marker --> untouched\n```'));
  assert.ok(output.includes('data-fig="part/chapter#0"'));
  assert.ok(output.includes('data-fig="part/chapter#1"'));
});

test('replacesBlock replaces the matching bare fence and leaves other fences routed', () => {
  const registered = makeFigure({ marker: undefined, replacesBlock: 1 });
  const registry = new Map([['fixture/part/chapter#1', registered]]);
  const body = '```\na ──► b\n```\n\n```\nc ──► d\n```';
  const output = replaceDiagrams(body, 'fixture', 'part/chapter', registry);
  assert.ok(output.includes('data-fig="part/chapter#0"'));
  assert.ok(output.includes('data-fig="part/chapter#block-1"'));
  assert.ok(output.includes('a ──► b') === false);
  assert.ok(output.includes('c ──► d') === false);
});

test('out-of-range replacesBlock fails instead of silently dropping a figure', () => {
  const registered = makeFigure({ marker: undefined, replacesBlock: 2 });
  const registry = new Map([['fixture/part/chapter#2', registered]]);
  assert.throws(
    () => replaceDiagrams('```\na ──► b\n```', 'fixture', 'part/chapter', registry),
    /replacesBlock.*2.*out of range/i,
  );
});
