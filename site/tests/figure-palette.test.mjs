// 调色重映射守卫：全部图输出零残留旧色、幂等、不伤文本/引用、属性上下文正确
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { recolor, unmapped } from '../scripts/lib/figure-palette.mjs';

const figDir = new URL('../scripts/lib/figures/', import.meta.url);

async function allFigures() {
  const all = [];
  const { SIGNATURE_FIGURES } = await import('../scripts/lib/figures-signature.mjs');
  all.push(...SIGNATURE_FIGURES);
  for (const f of readdirSync(figDir).filter((x) => x.endsWith('.mjs'))) {
    const mod = await import(new URL(`../scripts/lib/figures/${f}`, import.meta.url));
    if (mod.FIGURES) all.push(...mod.FIGURES);
  }
  return all;
}

test('全部图输出：重映射后零残留旧色', async () => {
  const figs = await allFigures();
  assert.ok(figs.length > 1000, `图数量异常: ${figs.length}`);
  const bad = [];
  for (const fig of figs) {
    const left = unmapped(recolor(fig.svg()));
    if (left.length) bad.push(`${fig.dim ?? 'models'}/${fig.slug}「${fig.title}」: ${left.join(', ')}`);
  }
  assert.deepEqual(bad, [], `未映射颜色:\n${bad.slice(0, 10).join('\n')}`);
});

test('重映射幂等（scene 内 + 管线注入点双重通过安全）', async () => {
  const figs = await allFigures();
  for (const fig of figs.slice(0, 120)) {
    const once = recolor(fig.svg());
    assert.equal(recolor(once), once, `${fig.title} 非幂等`);
  }
});

test('文本内容与 url(#id) 引用不受重映射影响', () => {
  const svg =
    '<svg><text x="1" y="2">Issue #491 与 KEP #597/#747</text>' +
    '<rect fill="url(#c5e-panel)" stroke="#cbb98d"/>' +
    '<path id="c9b-e0" d="M0 0"/><circle fill="url(#c9b-warm)"/></svg>';
  const out = recolor(svg);
  assert.ok(out.includes('Issue #491 与 KEP #597/#747'), '文本被误改');
  assert.ok(out.includes('url(#c5e-panel)'), '渐变引用被误改');
  assert.ok(out.includes('id="c9b-e0"'), '路径 id 被误改');
  assert.ok(out.includes('stroke="var(--fig-cache-stroke)"'), '属性色未重映射');
});

test('单引号属性同样重映射（C1 假阴守卫）', () => {
  const svg =
    "<svg viewBox='0 0 720 300'><stop stop-color='#f5efe2'/>" +
    "<path stroke='#a9a498' fill='none'/><feDropShadow flood-color='#181b20'/>" +
    "<rect style='fill:#ece1cb'/><text x='36' y='40' font-size='9'>短注</text></svg>";
  const out = recolor(svg);
  assert.ok(out.includes("stop-color='var(--fig-cache-fill)'"));
  assert.ok(out.includes("stroke='var(--fig-edge-opaque)'"));
  assert.ok(out.includes("flood-color='var(--fig-drop)'"));
  assert.ok(out.includes("style='fill:var(--fig-cache-fill-strong)'"));
  assert.deepEqual(unmapped(out), []);
});

test('未定义令牌回退收编；无限循环改有限次', () => {
  const svg =
    '<svg viewBox="0 0 720 300"><rect fill="var(--cache, #f3ecdc)"/>' +
    '<circle r="4"><animateMotion dur="2s" repeatCount="indefinite"/></circle></svg>';
  const out = recolor(svg);
  assert.ok(out.includes('fill="var(--fig-cache-fill)"'));
  assert.ok(out.includes('repeatCount="3"'));
  assert.ok(!out.includes('indefinite'));
});

test('选择性字号下限：贴边长注保留原字号（内容锁几何）', () => {
  const long = '这是一条贴边的长注释文字，提到十一像素就会溢出 viewBox 右缘所以必须保留原字号，再补一些汉字确保估宽加上安全余量后仍然贴边不可提';
  const svg =
    `<svg viewBox="0 0 720 300"><text x="36" y="40" font-size="9">${long}</text>` +
    '<text x="36" y="80" font-size="9">短注</text></svg>';
  const out = recolor(svg);
  assert.ok(out.includes(`font-size="9">${long}`), '贴边长注被盲提字号');
  assert.ok(out.includes('font-size="11">短注'), '有空间的小字未提');
});

test('flood-color 走投影令牌；rgb 字面量与字体属性重映射', () => {
  const svg =
    '<svg><feDropShadow flood-color="#181b20" flood-opacity="0.1"/>' +
    '<path stroke="rgb(24 27 32 / 0.45)" fill="rgb(168 50 40 / 0.03)"/>' +
    '<text font-family="IBM Plex Mono, monospace" style="fill:#a83228;stroke:#fff">x</text></svg>';
  const out = recolor(svg);
  assert.ok(out.includes('flood-color="var(--fig-drop)"'));
  assert.ok(out.includes('stroke="var(--fig-ink-45)"'));
  assert.ok(out.includes('fill="var(--fig-seal-03)"'));
  assert.ok(out.includes('font-family="var(--font-mono)"'));
  assert.ok(out.includes('style="fill:var(--fig-seal);stroke:var(--fig-knockout)"'));
});
