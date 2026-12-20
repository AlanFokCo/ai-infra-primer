import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { FIGURES } from '../scripts/lib/figures/inference-part04.mjs';

const chapterPath = fileURLToPath(new URL('../../inference/04-scheduling-and-batching/01-continuous-batching.md', import.meta.url));
const gatePath = fileURLToPath(new URL('../../scripts/wf-gate.py', import.meta.url));
const chapter = readFileSync(chapterPath, 'utf8');

function parseBlocks(source) {
  const program = [
    'import importlib.util, json, sys',
    'path = sys.argv[1]',
    'spec = importlib.util.spec_from_file_location("wf_gate", path)',
    'module = importlib.util.module_from_spec(spec)',
    'sys.modules[spec.name] = module',
    'spec.loader.exec_module(module)',
    'blocks = module.parse_blocks(sys.stdin.read())',
    'print(json.dumps([{"id": b.id, "kind": b.kind, "section": b.section, "ordinal": b.ordinal, "body": b.body, "displayOrdinal": b.display_ordinal, "fenceOrdinal": b.fence_ordinal} for b in blocks]))',
  ].join('\n');
  return JSON.parse(execFileSync('python3', ['-I', '-c', program, gatePath], {
    input: source,
    encoding: 'utf8',
  }));
}

const blocks = parseBlocks(chapter);
const sectionOne = blocks.filter((block) => block.section === '1');

test('section 1 opens with two mini-scenario prose blocks followed by fence 0', () => {
  const contentBlocks = sectionOne.filter((block) => !/^<!-- premise:[A-Za-z][A-Za-z0-9_-]* -->$/.test(block.body));
  assert.deepEqual(contentBlocks.slice(1, 4).map((block) => block.kind), ['prose', 'prose', 'fence']);
  const opening = contentBlocks.slice(1, 3).map((block) => block.body).join('\n');
  assert.match(opening, /R1、R2、R3、R4 分别只需要 2、4、3、8 个输出 token/);
  assert.match(opening, /R5 在 iter3 到达/);
  assert.equal(contentBlocks[3].fenceOrdinal, 0);
  for (const [request, tokens] of [['R1', 2], ['R2', 4], ['R3', 3], ['R4', 8]]) {
    const label = new RegExp(`${request}\\(${tokens}tok\\)`, 'g');
    assert.equal((contentBlocks[3].body.match(label) || []).length, 2,
      `${request} must be bound to ${tokens} token in both timeline panels`);
  }
});

test('display and fence ordinals are stable and the aggregate follows display 1', () => {
  const displays = blocks.filter((block) => block.kind === 'display');
  assert.deepEqual(displays.map((block) => block.displayOrdinal), [0, 1, 2, 3]);
  assert.deepEqual(displays.map((block) => block.body.match(/\\qquad \((\d)\)/)?.[1]), ['1', '2', '3', '4']);
  for (const display of displays) assert.ok(display.body.includes('**符号**'));

  const fences = blocks.filter((block) => block.kind === 'fence');
  assert.deepEqual(fences.map((block) => block.fenceOrdinal), [0, 1, 2, 3, 4]);
  const fenceZero = sectionOne.find((block) => block.fenceOrdinal === 0);
  const displayOne = sectionOne.find((block) => block.displayOrdinal === 0);
  const displayTwo = sectionOne.find((block) => block.displayOrdinal === 1);
  assert.ok(fenceZero.ordinal < displayOne.ordinal, 'mini timeline must precede display (1)');
  assert.ok(displayOne.ordinal < displayTwo.ordinal, 'display (1) must precede display (2)');

  const aggregate = sectionOne[displayOne.ordinal + 1];
  assert.equal(aggregate.kind, 'prose');
  for (const token of ['8 simultaneous', '7×64+512', '960', '4096', '23.4%']) {
    assert.ok(aggregate.body.includes(token), `aggregate is missing ${token}`);
  }
});

test('the static pilot uses no new source marker or afterHeading insertion', () => {
  assert.ok(!chapter.includes('<!-- fig:'));
  assert.ok(!chapter.includes('continuous-mini-timeline'));
});

test('figure map has exactly four classified registrations and no automatic entries', () => {
  const figures = FIGURES.filter((figure) => figure.dim === 'inference' && figure.slug === '04-scheduling-and-batching/01-continuous-batching');
  assert.equal(figures.length, 4);
  assert.deepEqual(new Set(figures.map((figure) => figure.svg.name)), new Set([
    'staticVsContinuous',
    'orcaIteration',
    'selectiveBatching',
    'stepLoop',
  ]));
  assert.equal(new Set(figures.map((figure) => figure.svg)).size, 4);

  const byName = Object.fromEntries(figures.map((figure) => [figure.svg.name, figure]));
  assert.equal(byName.staticVsContinuous.replacesBlock, 0);
  assert.equal(byName.staticVsContinuous.presentation, 'hero');
  assert.ok(byName.orcaIteration.afterHeading instanceof RegExp);
  assert.ok(byName.orcaIteration.afterHeading.test('## 2. Orca'));
  assert.equal(byName.orcaIteration.presentation, 'reference');
  assert.equal(byName.selectiveBatching.replacesBlock, 1);
  assert.equal(byName.selectiveBatching.presentation, 'support');
  assert.equal(byName.stepLoop.replacesBlock, 2);
  assert.equal(byName.stepLoop.presentation, 'support');

  for (const figure of figures) {
    assert.notEqual(figure.presentation, 'source-only');
    assert.ok(!Object.hasOwn(figure, 'automatic'));
    assert.ok(!Object.hasOwn(figure, 'autoBlock'));
  }
  assert.ok(!figures.some((figure) => String(figure.key ?? '').includes('#auto-block-')));
});

test('every distinct correctness premise has a unique source marker', () => {
  const actual = [...chapter.matchAll(/<!-- premise:([A-Za-z][A-Za-z0-9_-]*) -->/g)].map((match) => match[1]);
  const expected = [
    'cb-mini-workload-scope',
    'cb-aggregate-workload-scope',
    'cb-eta-slot-accounting',
    'cb-padding-workload-scope',
    'cb-padding-flops-approximation',
    'cb-padding-hardware-example',
    'cb-hol-aggregate-step-time',
    'cb-orca-fcfs-service-order',
    'cb-orca-reservation',
    'cb-selective-position-wise',
    'cb-selective-kv-isolation',
    'cb-step-bandwidth-bound',
    'cb-step-geometry-example',
    'cb-eta-assumptions',
    'cb-aggregate-gain-example',
    'cb-orca-system-comparison',
    'cb-equal-step',
    'cb-sglang-chunked-merge',
    'cb-overlap-semantics',
    'cb-iteration-limits',
  ];
  assert.deepEqual([...actual].sort(), [...expected].sort());
  assert.equal(new Set(actual).size, actual.length);
});

test('only the summary lookup table is placed in an audit disclosure', () => {
  const summary = chapter.slice(chapter.indexOf('## 总结'), chapter.indexOf('## 练习'));
  assert.ok(summary.includes('<summary>查证</summary>'));
  assert.ok(summary.includes('本章论断与公式索引'));
  assert.equal((summary.match(/<details\b/g) || []).length, 1);
  assert.equal((summary.match(/<\/details>/g) || []).length, 1);
  const detailsOpen = summary.indexOf('<details');
  const tableHeader = summary.indexOf('| 论断 | 回指 |');
  const detailsClose = summary.indexOf('</details>');
  assert.ok(detailsOpen >= 0 && detailsOpen < tableHeader && tableHeader < detailsClose,
    'the summary table must be inside the native details block');
  assert.ok(summary.slice(detailsOpen, detailsClose).includes('<p>本章论断与公式索引</p>'));
  // Load-bearing: no blank line before <details>, so the table keeps its
  // conserved block identity; a formatter must not split the summary block.
  assert.ok(summary.includes('供查阅。\n<details'), 'blank line before native details would change block identity');
  const exercises = chapter.slice(chapter.indexOf('## 练习'));
  assert.ok(!exercises.includes('<details'));
  assert.ok(!exercises.includes('> **查证**'));
});
