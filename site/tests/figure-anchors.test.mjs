import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
const figDir = new URL('../scripts/lib/figures/', import.meta.url);
const chapterSrc = (dim, slug) => readFileSync(new URL(`../../${dim}/${slug}.md`, import.meta.url), 'utf8');
const headingLines = (src) => src.split('\n').filter(l => /^#{2,3}\s/.test(l));
const anchorMatches = (fig, src) => headingLines(src).some(l => fig.afterHeading.test(l));

test('每个注册 afterHeading 确在其目标章匹配', async () => {
  const { SIGNATURE_FIGURES } = await import('../scripts/lib/figures-signature.mjs');
  const all = [...SIGNATURE_FIGURES];
  for (const f of readdirSync(figDir).filter(f => f.endsWith('.mjs'))) {
    const mod = await import(new URL(`../scripts/lib/figures/${f}`, import.meta.url));
    if (mod.FIGURES) all.push(...mod.FIGURES);
  }
  for (const fig of all.filter(f => f.afterHeading)) {
    const src = chapterSrc(fig.dim ?? 'models', fig.slug);
    assert.ok(anchorMatches(fig, src), `${fig.dim ?? 'models'}/${fig.slug} 的 afterHeading ${fig.afterHeading} 无匹配标题`);
  }
});
test('失配 afterHeading 被检出（负例）', () => {
  assert.equal(anchorMatches({ afterHeading: /^## 99\. / }, '## 1. 甲\n## 2. 乙'), false);
});
