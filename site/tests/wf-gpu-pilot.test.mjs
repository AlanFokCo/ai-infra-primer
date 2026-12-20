import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createMarkdownProcessor } from '@astrojs/markdown-remark';
import astroConfig from '../astro.config.mjs';
import { FIGURES } from '../scripts/lib/figures/gpu-p06.mjs';

const chapterPath = fileURLToPath(new URL('../../gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md', import.meta.url));
const gatePath = fileURLToPath(new URL('../../scripts/wf-gate.py', import.meta.url));
const ledgerPath = fileURLToPath(new URL('../../docs/reviews/w-f/gpu-06-03-flashattention-kernel.md', import.meta.url));
const chapter = readFileSync(chapterPath, 'utf8');

const SLUG = '06-low-precision-attention-kernels/03-flashattention-kernel';
const CHAPTER_REL = 'gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md';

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

function loadLedger() {
  if (!existsSync(ledgerPath)) return null;
  const text = readFileSync(ledgerPath, 'utf8');
  const fences = [...text.matchAll(/^```json[ \t]*\n([\s\S]*?)^```[ \t]*$/gm)];
  assert.equal(fences.length, 1, 'ledger must contain exactly one json fence');
  return JSON.parse(fences[0][1]);
}

let chapterHtml;
async function renderChapter() {
  if (!chapterHtml) {
    const processor = await createMarkdownProcessor(astroConfig.markdown);
    chapterHtml = String((await processor.render(chapter, { fileURL: new URL('file:///chapter.md') })).code);
  }
  return chapterHtml;
}

const blocks = parseBlocks(chapter);
const figures = FIGURES.filter((figure) => figure.dim === 'gpu' && figure.slug === SLUG);
const byName = Object.fromEntries(figures.map((figure) => [figure.svg.name, figure]));
const displayFour = blocks.find((block) => block.kind === 'display' && block.body.includes('\\qquad (4)'));

test('displays (1)-(8) and their display+symbol units keep content and relative order', () => {
  const displays = blocks.filter((block) => block.kind === 'display');
  assert.equal(displays.length, 8);
  assert.deepEqual(displays.map((block) => block.displayOrdinal), [0, 1, 2, 3, 4, 5, 6, 7]);
  assert.deepEqual(
    displays.map((block) => block.body.match(/\\qquad \((\d)\)/)?.[1]),
    ['1', '2', '3', '4', '5', '6', '7', '8'],
  );
  const attached = displays
    .filter((block) => block.body.includes('**符号**'))
    .map((block) => block.body.match(/\\qquad \((\d)\)/)?.[1]);
  assert.deepEqual(attached, ['4', '6', '8'], 'symbol paragraphs must stay welded to displays (4)(6)(8)');
  for (const display of displays.filter((block) => block.body.includes('**符号**'))) {
    const close = display.body.indexOf('$$', display.body.indexOf('$$') + 2);
    assert.ok(display.body.indexOf('**符号**') > close, 'symbol text must follow the closing $$ inside one unit');
  }
});

test('all fences keep content and relative order', () => {
  const fences = blocks.filter((block) => block.kind === 'fence');
  assert.deepEqual(fences.map((block) => block.fenceOrdinal), [0, 1, 2]);
  assert.match(fences[0].body, /^```\nFA2 mainloop 每迭代/);
  assert.match(fences[1].body, /^```cpp\n\/\/ csrc\/flash_attn\/src\/softmax\.h L146-165/);
  assert.match(fences[2].body, /^```cpp\n\/\/ hopper\/mainloop_fwd_sm90_tma_gmma_ws\.hpp L351-355/);
});

test('figure map is exactly the five classified figures with no automatic entry', () => {
  assert.equal(figures.length, 5);
  assert.deepEqual(
    figures.map((figure) => figure.svg.name),
    ['faTileBudget', 'fa2Mainloop', 'fa3Pingpong', 'faTraffic', 'fa4Asym'],
  );
  assert.equal(byName.faTileBudget.presentation, 'hero');
  assert.equal(byName.faTileBudget.replacesBlock, undefined);
  assert.ok(byName.faTileBudget.afterHeading.test('## 3. tile 预算：shared 三份与 register 上限（命题 1）'));

  assert.equal(byName.fa2Mainloop.presentation, 'support');
  assert.equal(byName.fa2Mainloop.replacesBlock, 0);
  assert.equal(byName.fa2Mainloop.afterHeading, undefined);

  assert.equal(byName.fa3Pingpong.presentation, 'hero');
  assert.ok(byName.fa3Pingpong.afterHeading.test('## 5. FA3 逐行讲解：warp specialization、TMA 与 pingpong'));

  assert.equal(byName.faTraffic.presentation, 'support');
  assert.ok(byName.faTraffic.afterHeading.test('## 6. GPU 侧精确 HBM 流量（命题 2）与定理核对'));

  assert.equal(byName.fa4Asym.presentation, 'reference');
  assert.ok(byName.fa4Asym.afterHeading.test('## 7. FA4 Blackwell：asymmetric scaling 与 tcgen05'));

  for (const figure of figures) {
    assert.notEqual(figure.presentation, 'source-only');
    assert.ok(['hero', 'support', 'reference'].includes(figure.presentation));
    assert.ok(!Object.hasOwn(figure, 'automatic'));
    assert.ok(!Object.hasOwn(figure, 'autoBlock'));
  }
  assert.ok(!figures.some((figure) => String(figure.key ?? '').includes('#auto-block-')));
  const anchorKeys = figures.map((figure) => (
    figure.afterHeading ? `heading:${figure.afterHeading}` : `block:${figure.replacesBlock}`
  ));
  assert.equal(new Set(anchorKeys).size, figures.length, 'duplicate same-anchor registration');
  assert.ok(!chapter.includes('<!-- fig:'));
});

test('first physical tile figure is after §2 definitions, at the §3 anchor, before display (4)', () => {
  assert.equal(figures[0].svg.name, 'faTileBudget');
  assert.ok(figures[0].afterHeading instanceof RegExp);
  assert.equal(figures[0].replacesBlock, undefined);
  assert.ok(displayFour, 'display (4) must exist');

  const headingLines = [...chapter.matchAll(/^#{2,3} .*$/gm)].map((match) => match[0]);
  for (const figure of figures) {
    if (!figure.afterHeading) continue;
    for (const heading of headingLines) {
      if (/^## [12]\. /.test(heading)) {
        assert.ok(!figure.afterHeading.test(heading), `figure anchored before §2: ${figure.svg.name} @ ${heading}`);
      }
    }
  }

  const h2 = chapter.indexOf('## 2.');
  const h3 = chapter.indexOf('## 3.');
  const displayFourAt = chapter.indexOf(displayFour.body);
  assert.ok(h2 >= 0 && h3 > h2 && displayFourAt > h3, '§2 -> §3 -> display (4) source order');
  assert.ok(figures[0].afterHeading.test(chapter.slice(h3, chapter.indexOf('\n', h3))), '§3 anchor must match the §3 heading');

  const beforeTwo = chapter.slice(0, h2);
  assert.doesNotMatch(beforeTwo, /S\/P\/O|acc_[so]\b/, 'S/P/O must not appear before §2 defines the math');
});

test('§3 introduces Q/K/V tiles and O/S/P accumulators at their physical locations before display (4)', () => {
  const start = chapter.indexOf('## 3.');
  const end = chapter.indexOf(displayFour.body);
  assert.ok(start >= 0 && end > start);
  const intro = chapter.slice(start, end);
  for (const token of ['Q tile', 'K tile', 'V tile', 'acc_s', 'acc_o', 'shared', '寄存器']) {
    assert.ok(intro.includes(token), `§3 physical-object introduction is missing ${token}`);
  }
});

test('§1 opens with the 14.2x conflict and folds long audit material in place', () => {
  const sectionOne = blocks.filter((block) => block.section === '1');
  const content = sectionOne.filter((block) => !/^<!-- premise:[A-Za-z][A-Za-z0-9_-]* -->$/.test(block.body));
  assert.equal(content[0].kind, 'h2');
  assert.equal(content[1].kind, 'prose');
  assert.match(content[1].body, /14\.2/);
  assert.match(content[1].body, /两种不同的资源上限/);

  const folded = content.slice(2);
  assert.equal(folded.length, 5, 'hardware inventory, configs, symbol translation, review scope, version anchor');
  for (const block of folded) {
    assert.equal(block.kind, 'callout');
    assert.match(block.body, /^> \*\*(查证|深读)\*\*：/);
  }
  const foldedText = folded.map((block) => block.body).join('\n');
  for (const token of ['H100 SXM', 'FA2 讲解配置', '记号按 models 4.1', '回顾范围', 'b038b4974f26']) {
    assert.ok(foldedText.includes(token), `§1 folded audit is missing ${token}`);
  }
});

test('opening 14.2x comparison keeps its single-head, non-causal workload scope premise', async () => {
  const marker = '<!-- premise:fa-14x-workload-scope -->';
  const markerAt = chapter.indexOf(marker);
  assert.ok(markerAt >= 0, 'missing 14.2x workload-scope premise marker');
  assert.ok(markerAt < chapter.indexOf('## 1.'), 'scope marker must precede the §1 opening');

  const sectionOne = blocks.filter((block) => block.section === '1');
  const content = sectionOne.filter((block) => !/^<!-- premise:[A-Za-z][A-Za-z0-9_-]* -->$/.test(block.body));
  assert.match(content[1].body, /14\.2 倍/);
  assert.match(content[1].body, /单头、非 causal/, 'the 14.2x scope qualifier must stay in the opening');

  const html = await renderChapter();
  assert.match(html, /<h2[^>]*data-caveat-id="fa-14x-workload-scope"/);
});

test('only the summary lookup table is folded with the native details pattern', () => {
  const summary = chapter.slice(chapter.indexOf('## 总结'), chapter.indexOf('## 练习'));
  assert.ok(summary.includes('<details class="learning-details" data-learning-details="查证">'));
  assert.ok(summary.includes('<summary>查证</summary>'));
  assert.ok(summary.includes('本章论断与公式索引'));
  assert.equal((summary.match(/<details\b/g) || []).length, 1);
  assert.equal((summary.match(/<\/details>/g) || []).length, 1);
  const open = summary.indexOf('<details');
  const header = summary.indexOf('| 论断 | 公式 / 数值 | 回指 |');
  const close = summary.indexOf('</details>');
  assert.ok(open >= 0 && open < header && header < close, 'summary table must sit inside the details block');
  // Load-bearing: no blank line before <details> keeps 总结:1 + table at their conserved ordinals.
  assert.ok(summary.includes('供查阅。\n<details'), 'blank line before native details would change block identity');
  // Load-bearing: a blank line after </p> lets Markdown parse the table inside raw <details>.
  assert.ok(summary.includes('</p>\n\n| 论断 |'), 'blank line before the table is required');
  const exercises = chapter.slice(chapter.indexOf('## 练习'));
  assert.ok(!exercises.includes('<details'));
});

test('every correctness premise has one unique visible data-caveat-id', async () => {
  const expected = [...chapter.matchAll(/<!-- premise:([A-Za-z][A-Za-z0-9_-]*) -->/g)].map((match) => match[1]);
  assert.ok(expected.length > 0);
  assert.equal(new Set(expected).size, expected.length, 'duplicate premise marker');
  for (const id of ['fa-raux', 'fa-sigma-ideal-sharing', 'fa-b200-parity', 'fa-traffic-no-l2', 'fa-fa4-exp-estimate']) {
    assert.ok(expected.includes(id), `missing required premise ${id}`);
  }

  const ledger = loadLedger();
  assert.ok(ledger, 'ledger must exist');
  const correctness = ledger.caveats
    .filter((caveat) => caveat.classification === 'correctness-premise')
    .map((caveat) => caveat.id);
  const audits = ledger.caveats.filter((caveat) => caveat.classification === 'audit');
  assert.equal(correctness.length, 22, '22 correctness premises');
  assert.equal(audits.length, 17, '17 audit entries');
  assert.equal(ledger.caveats.length, 39, '39 total caveat entries');
  assert.deepEqual([...correctness].sort(), [...expected].sort(), 'ledger correctness premises must equal source markers');

  const html = await renderChapter();
  const actual = [...html.matchAll(/data-caveat-id="([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual([...actual].sort(), [...expected].sort());
  assert.equal(new Set(actual).size, actual.length, 'duplicate data-caveat-id');
  assert.ok(!html.includes('premise:'));

  let depth = 0;
  for (const event of html.matchAll(/<details\b|<\/details>|data-caveat-id="([^"]+)"/g)) {
    if (event[0].startsWith('<details')) depth += 1;
    else if (event[0] === '</details>') depth -= 1;
    else assert.equal(depth, 0, `correctness premise ${event[1]} is inside a disclosure`);
  }

  const learningDetails = [...html.matchAll(/<details class="learning-details"[^>]*>[\s\S]*?<\/details>/g)].map((match) => match[0]);
  assert.ok(
    learningDetails.some((details) => details.includes('<summary>查证</summary>') && details.includes('<table>')),
    'the summary table must render inside its native details block',
  );
});

test('ledger is a complete fixed-baseline map without duplicate-of', () => {
  const ledger = loadLedger();
  assert.ok(ledger, 'ledger must exist');
  assert.equal(ledger.version, 1);
  assert.equal(ledger.chapter, CHAPTER_REL);
  assert.deepEqual([...ledger.explanatoryMath].sort(), [
    '$P$',
    '$T_M \\times T_N$',
    '$T_M \\times d_{\\mathrm{head}}$',
    '$O = PV$',
    '$S = Q \\cdot K^{\\top}$',
    '$acc_o$',
    '$acc_s$',
    '$acc_s$',
  ].sort());
  assert.ok(Array.isArray(ledger.moves) && ledger.moves.length > 0);
  assert.ok(ledger.moves.every((move) => move.type !== 'duplicate-of'), 'duplicate-of is forbidden');
  assert.ok(ledger.moves.every((move) => ['keep', 'wrap-in-place', 'move-within-section'].includes(move.type)));
  assert.ok(ledger.caveats.every((caveat) => (
    typeof caveat.id === 'string'
    && ['correctness-premise', 'audit'].includes(caveat.classification)
    && typeof caveat.text === 'string'
  )));
});