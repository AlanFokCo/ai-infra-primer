import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createMarkdownProcessor } from '@astrojs/markdown-remark';
import astroConfig from '../astro.config.mjs';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeRaw from 'rehype-raw';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';
import { rehypeLearningDetails } from '../scripts/lib/rehype-learning-details.mjs';
import { insertMarkerFigures, renderRegisteredFigure } from '../scripts/lib/figure-routing.mjs';

function render(source) {
  const processor = unified()
    .use(remarkParse)
    .use(remarkGfm)
    .use(remarkMath)
    .use(remarkRehype, { allowDangerousHtml: true })
    .use(rehypeRaw)
    .use(rehypeKatex, { strict: false, throwOnError: false, trust: true })
    .use(rehypeLearningDetails)
    .use(rehypeStringify);
  return String(processor.processSync(source));
}

test('premise comments attach unique data-caveat-id values to the next blocks', () => {
  const html = render([
    '<!-- premise:first-assumption -->',
    '',
    'Visible premise with $x$.',
    '',
    '<!-- premise:second-assumption -->',
    '',
    '- visible item',
  ].join('\n'));
  assert.match(html, /<p data-caveat-id="first-assumption">/);
  assert.match(html, /<ul data-caveat-id="second-assumption">/);
  assert.equal((html.match(/data-caveat-id=/g) || []).length, 2);
  assert.ok(!html.includes('premise:'));
});

test('duplicate premise IDs fail closed', () => {
  const source = [
    '<!-- premise:duplicate -->',
    '',
    'First.',
    '',
    '<!-- premise:duplicate -->',
    '',
    'Second.',
  ].join('\n');
  assert.throws(() => render(source), /duplicate premise.*duplicate/i);
});

test('orphan premise comments fail closed', () => {
  assert.throws(() => render('Text.\n\n<!-- premise:orphan -->'), /orphan premise.*orphan/i);
});

test('查证 and 深读 blockquotes become closed native details without changing math', () => {
  const html = render([
    '> **查证**：核对 $x + y$',
    '>',
    '> 第二段。',
    '',
    '> **深读**：扩展材料',
  ].join('\n'));
  assert.equal((html.match(/<details/g) || []).length, 2);
  assert.equal((html.match(/<blockquote/g) || []).length, 0);
  assert.ok(!html.includes('<details open'));
  assert.ok(html.includes('<summary>查证</summary>'));
  assert.ok(html.includes('<summary>深读</summary>'));
  assert.ok(html.includes('第二段。'));
  assert.ok(html.includes('<annotation encoding="application/x-tex">x + y</annotation>'));
});

test('an ordinary blockquote is not heuristically folded', () => {
  const html = render('> **说明**：保持原样');
  assert.ok(html.includes('<blockquote>'));
  assert.ok(!html.includes('<details'));
});

test('a premise attached to a disclosure is a build error', () => {
  const source = '<!-- premise:hidden -->\n\n> **查证**：不得折叠正确性前提';
  assert.throws(() => render(source), /premise.*details|correctness premise/i);
});

test('a premise nested inside a disclosure is a build error', () => {
  const source = '> **深读**：审计材料\n>\n> <!-- premise:hidden -->\n>\n> 不得折叠正确性前提';
  assert.throws(() => render(source), /premise.*details|correctness premise/i);
});

test('an existing caveat ID nested inside a disclosure is a build error', () => {
  const source = '> **查证**：审计材料\n>\n> <span data-caveat-id="hidden">不得折叠</span>';
  assert.throws(() => render(source), /caveat.*details|correctness premise/i);
});

test('a premise attached to native details is a build error', () => {
  const source = '<!-- premise:hidden -->\n\n<details><summary>Audit</summary><p>Hidden</p></details>';
  assert.throws(() => render(source), /premise.*details|correctness premise/i);
});

test('a premise nested inside native details is a build error', () => {
  const source = '<details>\n<summary>Audit</summary>\n<!-- premise:hidden -->\n<p>Hidden</p>\n</details>';
  assert.throws(() => render(source), /premise.*details|correctness premise/i);
});

test('a premise attached to a wrapper containing native details is a build error', () => {
  const source = '<!-- premise:hidden -->\n\n<div><details><summary>Audit</summary><p>Hidden premise</p></details></div>';
  assert.throws(() => render(source), /premise.*details|correctness premise/i);
});

test('a premise attached to a wrapper containing reference details is a build error', () => {
  const figure = {
    dim: 'fixture',
    slug: 'part/chapter',
    marker: 'wrapped-reference-figure',
    title: 'Wrapped reference figure',
    presentation: 'reference',
    svg: () => '<svg viewBox="0 0 10 10"><text>reference</text></svg>',
  };
  const routed = insertMarkerFigures('<!-- premise:hidden -->\n\n<div>\n<!-- fig:wrapped-reference-figure -->\n</div>', {
    dim: 'fixture',
    slug: 'part/chapter',
    figures: [figure],
    render: (registered) => renderRegisteredFigure(registered, {
      dataFig: 'part/chapter#wrapped-reference-figure',
      recolor: (svg) => svg,
    }),
  });
  assert.ok(routed.includes('<div>\n<details class="fig-reference"'));
  assert.throws(() => render(routed), /premise.*details|correctness premise/i);
});

test('an existing caveat ID inside native details is a build error', () => {
  const source = '<details><summary>Audit</summary><p data-caveat-id="hidden">Hidden</p></details>';
  assert.throws(() => render(source), /caveat.*details|correctness premise/i);
});

test('a raw caveat wrapper containing native details is a post-fold build error', () => {
  const source = '<div data-caveat-id="hidden"><details><summary>Audit</summary><p>Hidden premise</p></details></div>';
  assert.throws(() => render(source), /caveat.*contain.*details|correctness premise/i);
});

test('a raw caveat wrapper containing generated reference details is a post-fold build error', () => {
  const figure = {
    dim: 'fixture',
    slug: 'part/chapter',
    marker: 'raw-reference-figure',
    title: 'Raw wrapped reference figure',
    presentation: 'reference',
    svg: () => '<svg viewBox="0 0 10 10"><text>reference</text></svg>',
  };
  const routed = insertMarkerFigures('<div data-caveat-id="hidden">\n<!-- fig:raw-reference-figure -->\n</div>', {
    dim: 'fixture',
    slug: 'part/chapter',
    figures: [figure],
    render: (registered) => renderRegisteredFigure(registered, {
      dataFig: 'part/chapter#raw-reference-figure',
      recolor: (svg) => svg,
    }),
  });
  assert.ok(routed.includes('data-caveat-id="hidden"'));
  assert.ok(routed.includes('<details class="fig-reference"'));
  assert.throws(() => render(routed), /caveat.*contain.*details|correctness premise/i);
});

test('a raw visible caveat wrapper without disclosures remains valid', () => {
  const html = render('<div data-caveat-id="visible"><p>Visible premise</p></div>');
  assert.match(html, /<div data-caveat-id="visible"><p>Visible premise<\/p><\/div>/);
});

test('a premise before a reference figure marker cannot target its generated details', () => {
  const figure = {
    dim: 'fixture',
    slug: 'part/chapter',
    marker: 'reference-figure',
    title: 'Reference figure',
    presentation: 'reference',
    svg: () => '<svg viewBox="0 0 10 10"><text>reference</text></svg>',
  };
  const routed = insertMarkerFigures('<!-- premise:hidden -->\n\n<!-- fig:reference-figure -->', {
    dim: 'fixture',
    slug: 'part/chapter',
    figures: [figure],
    render: (registered) => renderRegisteredFigure(registered, {
      dataFig: 'part/chapter#reference-figure',
      recolor: (svg) => svg,
    }),
  });
  assert.ok(routed.includes('<details class="fig-reference"'));
  assert.throws(() => render(routed), /premise.*details|correctness premise/i);
});

test('an inline premise comment is malformed instead of annotating an inline target', () => {
  const source = 'Before <!-- premise:inline --> <em>inline target</em>.';
  assert.throws(() => render(source), /malformed premise.*inline|block-level premise.*inline/i);
});

test('premise before display math annotates the KaTeX display and preserves its symbol table', () => {
  const html = render([
    '<!-- premise:formula-assumption -->',
    '',
    '$$',
    'a = b \\qquad (1)',
    '$$',
    '',
    '| 符号 | 含义 |',
    '| --- | --- |',
    '| $a$ | 左值 |',
  ].join('\n'));
  assert.match(html, /<span class="katex-display" data-caveat-id="formula-assumption">/);
  assert.ok(html.includes('<annotation encoding="application/x-tex">a = b \\qquad (1)</annotation>'));
  assert.ok(html.includes('<table>'));
  assert.ok(html.includes('左值'));
});

test('Task 1 block parser keeps a display and its symbol table adjacent', () => {
  const gate = fileURLToPath(new URL('../../scripts/wf-gate.py', import.meta.url));
  const source = [
    '## 1. Fixture',
    '',
    '<!-- premise:formula-assumption -->',
    '',
    '$$',
    'a = b \\qquad (1)',
    '$$',
    '',
    '| 符号 | 含义 |',
    '| --- | --- |',
    '| $a$ | 左值 |',
    '',
    '> **查证**：邻接关系保持',
  ].join('\n');
  const program = [
    'import importlib.util, json, sys',
    'path = sys.argv[1]',
    'spec = importlib.util.spec_from_file_location("wf_gate", path)',
    'module = importlib.util.module_from_spec(spec)',
    'spec.loader.exec_module(module)',
    'blocks = module.parse_blocks(sys.stdin.read())',
    'print(json.dumps([{"kind": b.kind, "body": b.body} for b in blocks]))',
  ].join('\n');
  const blocks = JSON.parse(execFileSync('python3', ['-I', '-c', program, gate], {
    input: source,
    encoding: 'utf8',
  }));
  const displays = blocks.filter((block) => block.kind === 'display');
  assert.equal(displays.length, 1);
  assert.ok(displays[0].body.includes('a = b \\qquad (1)'));
  assert.ok(displays[0].body.includes('| $a$ | 左值 |'));
});

// Production-order regression: @astrojs/markdown-remark appends its own
// rehypeRaw after user rehype plugins. These tests use the real processor and
// the project's actual astro.config.mjs, not a hand-built raw-first pipeline.
const chapterPath = fileURLToPath(new URL('../../inference/04-scheduling-and-batching/01-continuous-batching.md', import.meta.url));
let productionProcessor;
function productionMarkdown() {
  productionProcessor ??= createMarkdownProcessor(astroConfig.markdown);
  return productionProcessor;
}

test('the real Astro pipeline attaches every chapter premise as a unique visible caveat ID', async () => {
  const source = readFileSync(chapterPath, 'utf8');
  const processor = await productionMarkdown();
  const html = String((await processor.render(source, { fileURL: new URL('file:///chapter.md') })).code);
  const expected = [...source.matchAll(/<!-- premise:([A-Za-z][A-Za-z0-9_-]*) -->/g)].map((match) => match[1]);
  const actual = [...html.matchAll(/data-caveat-id="([^"]+)"/g)].map((match) => match[1]);
  assert.equal(expected.length, 20);
  assert.deepEqual([...actual].sort(), [...expected].sort());
  assert.equal(new Set(actual).size, actual.length);
  assert.ok(!html.includes('premise:'));
  const disclosure = html.match(/<details class="learning-details"[\s\S]*?<\/details>/);
  assert.ok(disclosure, 'learning-details disclosure must render');
  assert.ok(disclosure[0].includes('<table>'));
  assert.ok(disclosure[0].includes('<summary>查证</summary>'));
  assert.ok(!disclosure[0].includes('data-caveat-id='));
});

test('the real Astro pipeline folds 查证 blockquotes after raw parsing', async () => {
  const processor = await productionMarkdown();
  const html = String((await processor.render('> **查证**：核对 $x + y$', { fileURL: new URL('file:///fold.md') })).code);
  assert.equal((html.match(/<details/g) || []).length, 1);
  assert.ok(!html.includes('<blockquote'));
  assert.ok(!html.includes('<details open'));
  assert.ok(html.includes('<summary>查证</summary>'));
  assert.ok(html.includes('<annotation encoding="application/x-tex">x + y</annotation>'));
});

test('the real Astro plugin order fails closed around native details', async (t) => {
  t.mock.method(console, 'error', () => {});
  const processor = await productionMarkdown();
  const render = (source) => processor.render(source, { fileURL: new URL('file:///fixture.md') });
  await assert.rejects(
    () => render('<!-- premise:hidden -->\n\n<details><summary>Audit</summary><p>Hidden</p></details>'),
    /premise hidden cannot be attached to details/,
  );
  await assert.rejects(
    () => render('<details><summary>Audit</summary>\n<!-- premise:hidden -->\n<p>Hidden</p>\n</details>'),
    /premise hidden cannot be nested in details/,
  );
  await assert.rejects(
    () => render('<!-- premise:dup -->\n\nOne.\n\n<!-- premise:dup -->\n\nTwo.'),
    /duplicate premise ID: dup/,
  );
});
