import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/tests$/, '');
const OUT = path.join(SITE, 'src/generated');

// training W0 c5d82a2 维度抽象后：manifest.dimensions.<key>.{parts,flat,stats} + 顶层 stats 总计；
// references.json 按维度 key 分组。本测试随 W6 五维合流刷新（2026-11-30）。
const DIM_ASSERTS = {
  models: { chapters: 51, parts: 10 },
  training: { chapters: 39, parts: 9 },
  inference: { chapters: 37, parts: 9 },
  gpu: { chapters: 41, parts: 11 },
  cluster: { chapters: 35, parts: 10 },
};

test('管线全量构建：五维度 203 章 / 49 Part / 无残留', () => {
  execFileSync('node', [path.join(SITE, 'scripts/build-content.mjs')], { stdio: 'pipe' });

  const manifest = JSON.parse(readFileSync(path.join(OUT, 'manifest.json'), 'utf8'));
  assert.deepEqual(Object.keys(manifest.dimensions).sort(), Object.keys(DIM_ASSERTS).sort());

  let grandChapters = 0;
  let grandParts = 0;
  let files = 0;
  for (const [dim, want] of Object.entries(DIM_ASSERTS)) {
    const d = manifest.dimensions[dim];
    assert.equal(d.parts.length, want.parts, `${dim} parts`);
    const totalChapters = d.parts.reduce((n, p) => n + p.chapters.length, 0);
    assert.equal(totalChapters, want.chapters, `${dim} chapters`);
    assert.equal(d.flat.length, want.chapters, `${dim} flat`);
    assert.equal(d.stats.chapters, want.chapters, `${dim} stats.chapters`);
    assert.equal(d.stats.parts, want.parts, `${dim} stats.parts`);
    grandChapters += totalChapters;
    grandParts += d.parts.length;

    // 生成章节文件计数与内容检查（chapters/<dim>/<partDir>/）
    for (const p of d.parts) {
      const dir = path.join(OUT, 'chapters', dim, p.dir);
      for (const f of readdirSync(dir)) {
        files += 1;
        const raw = readFileSync(path.join(dir, f), 'utf8');
        assert.ok(raw.startsWith('---\n'), `${dim}/${p.dir}/${f}: 缺 frontmatter`);
        // 相对链接不变式只约束正文（build-content L178 同口径）；frontmatter anchors 字段
        // 保留源链接语法是 pre-existing 行为（richText 不解析 markdown 链接，留未来 polish）。
        const body = raw.slice(raw.indexOf('\n---\n', 4) + 5);
        assert.ok(!body.includes('$`'), `${dim}/${p.dir}/${f}: $' 残留`);
        assert.ok(!/\\thinspace\b/.test(body), `${dim}/${p.dir}/${f}: \\thinspace 残留`);
        assert.ok(!body.includes('](../references.md'), `${dim}/${p.dir}/${f}: 相对链接残留`);
      }
    }
  }
  assert.equal(grandChapters, 203);
  assert.equal(grandParts, 49);
  assert.equal(files, 203);
  assert.equal(manifest.stats.chapters, 203);
  assert.equal(manifest.stats.parts, 49);

  // models flat 链完整性（维度内 pager）
  const flat = manifest.dimensions.models.flat;
  assert.equal(flat[0].num, '1.1');
  assert.equal(flat[50].num, '10.4');
  assert.equal(flat[0].prev, null);
  assert.equal(flat[0].next.num, '1.2');

  // references.json 按维度分组
  const refs = JSON.parse(readFileSync(path.join(OUT, 'references.json'), 'utf8'));
  assert.deepEqual(Object.keys(refs).sort(), Object.keys(DIM_ASSERTS).sort());
  for (const [dim, want] of Object.entries(DIM_ASSERTS)) {
    assert.equal(refs[dim].groups.length, want.parts, `${dim} refs groups`);
    assert.equal(typeof refs[dim].glossary, 'string', `${dim} 术语表字段缺失`);
    // training 术语表自 W0 起为占位注记（pre-existing，非本测试约束对象）；其余四维须有实表
    if (dim !== 'training') assert.ok(refs[dim].glossary.length > 100, `${dim} 术语表缺失`);
  }
  const modelsRefCount = refs.models.groups.reduce((n, g) => n + g.entries.length, 0);
  assert.ok(modelsRefCount > 100, `models refCount=${modelsRefCount}`);
  const clusterRefCount = refs.cluster.groups.reduce((n, g) => n + g.entries.length, 0);
  assert.ok(clusterRefCount >= 50, `cluster refCount=${clusterRefCount}`);
});
