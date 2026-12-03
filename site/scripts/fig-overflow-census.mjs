// 图排印普查：逐图逐 text 量 getBBox vs viewBox（铁律：文字不出 viewBox）。
// 用法：node scripts/fig-overflow-census.mjs [--raw]
//   默认量重映射+选择性字号下限后的输出；--raw 量作者原稿（区分存量缺陷与管线引入）。
// 存量缺陷清单（2026-12-03 普查：43 图 50 处，作者原稿即溢出）留待图质量波次修几何。
import { chromium } from 'playwright';
import { readdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { recolor } from './lib/figure-palette.mjs';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const RAW = process.argv.includes('--raw');
const dir = path.join(SITE, 'scripts/lib/figures');
const figs = [];
for (const f of readdirSync(dir).filter((x) => x.endsWith('.mjs'))) {
  const mod = await import(`${dir}/${f}`);
  for (const fig of mod.FIGURES ?? []) figs.push({ mod: f, ...fig });
}
const sig = await import('./lib/figures-signature.mjs');
for (const fig of sig.SIGNATURE_FIGURES) figs.push({ mod: 'core', ...fig });

const css = (p) => `<link rel="stylesheet" href="file://${path.join(SITE, 'src/styles', p)}">`;
const html =
  '<!doctype html><html><head><meta charset="utf-8">' + css('tokens.css') + css('figure.css') +
  '<style>body{margin:0}svg{display:block;width:720px}</style></head><body>' +
  figs.map((f, i) => `<div id="f${i}">${RAW ? f.svg() : recolor(f.svg())}</div>`).join('') +
  '</body></html>';
const outDir = path.join(SITE, 'qa');
writeFileSync(path.join(outDir, 'fig-census.html'), html);

const browser = await chromium.launch({ channel: 'chrome' });
const page = await (await browser.newContext({ viewport: { width: 800, height: 600 } })).newPage();
await page.goto('file://' + path.join(outDir, 'fig-census.html'));
const bad = await page.evaluate((n) => {
  const out = [];
  for (let i = 0; i < n; i++) {
    const svg = document.querySelector(`#f${i} svg`);
    if (!svg) continue;
    const vb = svg.viewBox.baseVal;
    svg.querySelectorAll('text, tspan').forEach((t) => {
      let b;
      try { b = t.getBBox(); } catch { return; }
      if (b.width === 0) return;
      if (b.x + b.width > vb.width + 0.5 || b.x < -0.5 || b.y + b.height > vb.height + 0.5 || b.y < -0.5) {
        out.push({ i, text: t.textContent.slice(0, 40), x: Math.round(b.x), r: Math.round(b.x + b.width), y: Math.round(b.y), b: Math.round(b.y + b.height), vw: vb.width, vh: vb.height, fs: t.getAttribute('font-size') });
      }
    });
  }
  return out;
}, figs.length);
await browser.close();
const byFig = new Map();
for (const b of bad) {
  if (!byFig.has(b.i)) byFig.set(b.i, []);
  byFig.get(b.i).push(b);
}
console.log(`[fig-census${RAW ? ' raw' : ''}] figures ${figs.length} | violating texts ${bad.length} | figures ${byFig.size}`);
for (const [i, list] of byFig) {
  const f = figs[i];
  console.log(`[${f.mod}] ${f.dim ?? 'models'}/${f.slug} 「${f.title}」`);
  for (const b of list.slice(0, 4)) console.log(`   "${b.text}" x${b.x}→${b.r} y${b.y}→${b.b} (vb ${b.vw}×${b.vh}) fs=${b.fs}`);
}
writeFileSync(path.join(outDir, `fig-overflow${RAW ? '-raw' : ''}.json`), JSON.stringify({ figs: figs.map((f) => ({ mod: f.mod, dim: f.dim ?? 'models', slug: f.slug, title: f.title })), bad }, null, 1));
