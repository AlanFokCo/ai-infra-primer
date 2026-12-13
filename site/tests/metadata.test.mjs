import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseChapter } from '../scripts/lib/metadata.mjs';

const chapter = (p) => readFileSync(new URL(`../../models/${p}`, import.meta.url), 'utf8');

test('H1 拆编号/中英标题', () => {
  const src = chapter('02-transformer-anatomy/03-attention-mechanism.md');
  const meta = parseChapter(src, 'models/02-transformer-anatomy/03-attention-mechanism.md');
  assert.equal(meta.num, '2.3');
  assert.equal(meta.titleZh, 'Attention 机制解剖');
  assert.equal(meta.titleEn, 'Anatomy of the Attention Mechanism');
  assert.equal(meta.partDir, '02-transformer-anatomy');
  assert.equal(meta.file, '03-attention-mechanism');
});

test('metadata 块三段切分', () => {
  const src = chapter('02-transformer-anatomy/03-attention-mechanism.md');
  const meta = parseChapter(src, 'models/02-transformer-anatomy/03-attention-mechanism.md');
  // hook 文案随 W-E 人话重写演进，断言结构而非具体措辞：非空、不含裸 |、三格前缀齐全
  assert.ok(meta.metaLine.positioning.length > 0 && !meta.metaLine.positioning.includes('|'));
  assert.ok(meta.metaLine.prerequisites.startsWith('前置：'));
  assert.ok(meta.metaLine.anchors.startsWith('锚点：'));
});

test('CJK 字数在合理区间（≥2500 字下限）', () => {
  const src = chapter('02-transformer-anatomy/03-attention-mechanism.md');
  const meta = parseChapter(src, 'models/02-transformer-anatomy/03-attention-mechanism.md');
  assert.ok(meta.cjkChars > 2500, `cjkChars=${meta.cjkChars}`);
});

test('证据等级集合', () => {
  const src = chapter('02-transformer-anatomy/03-attention-mechanism.md');
  const meta = parseChapter(src, 'models/02-transformer-anatomy/03-attention-mechanism.md');
  assert.ok(meta.evidenceLevels.includes('A'));
});

test('H1 不合规抛错', () => {
  assert.throws(() => parseChapter('# 没有编号的标题\n', 'models/x/y.md'), /H1 不符合/);
});

import { readdirSync } from 'node:fs';
const dims = ['models', 'training', 'inference', 'gpu', 'cluster'];
const chapterFiles = () => dims.flatMap(d =>
  readdirSync(new URL(`../../${d}/`, import.meta.url), { recursive: true })
    .filter(p => p.endsWith('.md') && !p.endsWith('README.md') && !p.endsWith('references.md'))
    .map(p => `${d}/${p}`));
test('每章 metadata 恰好 3 段（防多余 | 静默截断）', () => {
  for (const rel of chapterFiles()) {
    const src = readFileSync(new URL(`../../${rel}`, import.meta.url), 'utf8');
    const meta = parseChapter(src, rel);
    assert.equal(meta.metaLine.raw.split('|').length, 3, `${rel} metadata 字段数 ≠ 3`);
  }
});
