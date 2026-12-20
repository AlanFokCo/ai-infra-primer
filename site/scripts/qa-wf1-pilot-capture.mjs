// W-F1 Task 3: reproducible rendered-evidence capture for inference 4.1.
// Serves the built site (site/dist) under its GitHub-Pages base, then asserts and
// captures first-screen, default iter-3, aggregate, reduced-motion, no-JS and
// print-from-closed-details states at desktop 1440×900 and mobile 390×844.
//
// Usage (repo root):
//   npm --prefix site run build:content && npm --prefix site run build
//   node site/scripts/qa-wf1-pilot-capture.mjs [--out=site/qa/wf1-pilot-capture.json]
//
// Screenshots are deterministic under site/qa/; the JSON report lists every check.
// Build order matters: figures are baked into generated Markdown by build:content,
// so `astro build` alone can serve stale figure HTML. This script fails closed if the
// built page is older than the generated chapter it was built from.
import { chromium } from 'playwright';
import { createServer } from 'node:http';
import { mkdirSync, readFileSync, writeFileSync, existsSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const DIST = path.join(SITE, 'dist');
const BASE = '/ai-infra-primer';
const ROUTE = `${BASE}/inference/04-scheduling-and-batching/01-continuous-batching/`;
const FIG = '.fig-learning[data-learning-kind="stepper"]';
const OUT_DIR = path.join(SITE, 'qa');
const args = process.argv.slice(2);
const outArg = args.find((arg) => arg.startsWith('--out='));
const outPath = outArg ? path.resolve(process.cwd(), outArg.slice('--out='.length)) : path.join(OUT_DIR, 'wf1-pilot-capture.json');
const BUILT_HTML = path.join(DIST, 'inference/04-scheduling-and-batching/01-continuous-batching/index.html');
const GENERATED_MD = path.join(SITE, 'src/generated/chapters/inference/04-scheduling-and-batching/01-continuous-batching.md');

if (!existsSync(BUILT_HTML)) {
  console.error('[capture] dist missing; run `npm --prefix site run build:content && npm --prefix site run build` first');
  process.exit(2);
}
if (existsSync(GENERATED_MD) && statSync(GENERATED_MD).mtimeMs > statSync(BUILT_HTML).mtimeMs) {
  console.error('[capture] STALE DIST: generated chapter is newer than the built page; run `npm --prefix site run build:content && npm --prefix site run build`');
  process.exit(2);
}

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf', '.ico': 'image/x-icon', '.webp': 'image/webp',
  '.txt': 'text/plain; charset=utf-8', '.xml': 'application/xml', '.wasm': 'application/wasm',
};
const server = createServer((request, response) => {
  let p = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
  if (p.startsWith(BASE)) p = p.slice(BASE.length);
  if (p.endsWith('/')) p += 'index.html';
  const file = path.normalize(path.join(DIST, p));
  if (!file.startsWith(DIST)) { response.writeHead(403); response.end(); return; }
  let body;
  try { body = readFileSync(file); } catch { response.writeHead(404); response.end('not found'); return; }
  response.writeHead(200, { 'content-type': MIME[path.extname(file)] ?? 'application/octet-stream' });
  response.end(body);
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const PAGE_URL = `http://127.0.0.1:${server.address().port}${ROUTE}`;

mkdirSync(OUT_DIR, { recursive: true });
let checks = 0;
const failures = [];
const checkLog = [];
const check = (name, ok, detail = '') => {
  checks += 1;
  checkLog.push({ name, ok, ...(ok ? {} : { detail }) });
  if (ok) console.log(`[capture] ok ${name}`);
  else { failures.push({ name, detail }); console.error(`[capture] FAIL ${name}: ${detail}`); }
};

let browser;
try {
  browser = await chromium.launch({ channel: 'chrome' });
} catch (error) {
  console.error(`[capture] NOT VERIFIED: Chrome unavailable — ${error.message.split('\n')[0]}`);
  await new Promise((resolve) => server.close(resolve));
  process.exit(2);
}
console.log(`[capture] browser=chromium version=${browser.version()}`);

async function run() {
for (const vp of [{ name: 'desktop', width: 1440, height: 900 }, { name: 'mobile', width: 390, height: 844 }]) {
  const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height }, reducedMotion: 'no-preference' });
  const page = await ctx.newPage();
  await page.goto(PAGE_URL, { waitUntil: 'load' });
  await page.waitForTimeout(500);
  const top = await page.evaluate((figSel) => {
    const art = document.querySelector('article.prose');
    const h2 = art.querySelector('h2');
    const h2r = h2?.getBoundingClientRect();
    const paras = [...art.querySelectorAll('p')].filter((p) => !p.closest('details'));
    const visibleParas = paras.filter((p) => {
      const r = p.getBoundingClientRect();
      return r.height > 0 && r.top < innerHeight && r.bottom > 0 && p.textContent.trim().length > 0;
    });
    const fullyVisible = (p) => {
      if (!p) return false;
      const r = p.getBoundingClientRect();
      return r.height > 0 && r.top >= 0 && r.bottom <= innerHeight + 1 && p.textContent.trim().length > 0;
    };
    // Pin the fold assertion to §1's two specific opening paragraphs, not any two paragraphs.
    const opening1 = paras.find((p) => p.textContent.trim().startsWith('先看 mini timeline'));
    const opening2 = paras.find((p) => p.textContent.trim().startsWith('R5 在 iter3 到达'));
    const caveats = [...document.querySelectorAll('[data-caveat-id]')];
    const stepperText = document.querySelector(figSel)?.textContent ?? '';
    const specText = document.querySelector(`${figSel} script[data-learning-spec]`)?.textContent ?? '';
    const aggregateNumber = /23\.4|4\.27|(?:^|\D)(?:960|4096)(?:\D|$)/;
    const svgs = [...document.querySelectorAll('figure svg')];
    const calloutSvg = svgs.find((svg) => svg.textContent.includes('命题 2：position-wise'));
    let callout = { found: !!calloutSvg };
    if (calloutSvg) {
      const vb = calloutSvg.viewBox.baseVal;
      const lines = [...calloutSvg.querySelectorAll('text')]
        .filter((t) => /命题 2：|block-diagonal/.test(t.textContent))
        .map((t) => { const b = t.getBBox(); return { text: t.textContent.slice(0, 40), right: +(b.x + b.width).toFixed(1) }; });
      callout = {
        found: true,
        viewBoxWidth: vb.width,
        lines,
        fits: lines.length === 2 && lines.every((line) => line.right <= vb.width - 1),
        finalShort: calloutSvg.textContent.includes('任意划分「分块算再拼接 = 整批算」') && calloutSvg.textContent.includes('保持逐序列可见集时'),
      };
    }
    return {
      h2Visible: !!h2r && h2r.height > 0 && h2r.top < innerHeight && h2r.bottom > 0,
      opening1Full: fullyVisible(opening1),
      opening2Full: fullyVisible(opening2),
      openingTexts: [opening1?.textContent.trim().slice(0, 40), opening2?.textContent.trim().slice(0, 40)],
      visibleParagraphs: visibleParas.map((p) => p.textContent.trim().slice(0, 50)),
      active: document.querySelector(figSel)?.dataset.active,
      stepperText,
      noAggregateNumbers: !aggregateNumber.test(stepperText) && !aggregateNumber.test(specText),
      hOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      caveatCount: caveats.length,
      caveatsVisible: caveats.every((el) => el.checkVisibility()),
      caveatsInDetails: caveats.filter((el) => el.closest('details')).length,
      detailsClosed: [...document.querySelectorAll(`${figSel} .fig-learning-equivalent`)].every((d) => !d.open),
      callout,
    };
  }, FIG);
  check(`${vp.name}: first section heading visible`, top.h2Visible, JSON.stringify(top));
  check(`${vp.name}: §1 opening paragraphs 1 and 2 fully visible on first screen`, top.opening1Full && top.opening2Full, JSON.stringify({ opening: top.openingTexts, visible: top.visibleParagraphs }));
  check(`${vp.name}: default active state is iter-3`, top.active === 'iter-3', String(top.active));
  check(`${vp.name}: no horizontal document overflow`, top.hOverflow <= 1, String(top.hOverflow));
  check(`${vp.name}: 20 correctness premises visible, none in disclosures`, top.caveatCount === 20 && top.caveatsVisible && top.caveatsInDetails === 0, JSON.stringify({ count: top.caveatCount, visible: top.caveatsVisible, inDetails: top.caveatsInDetails }));
  check(`${vp.name}: stepper/spec have no aggregate numeric values (23.4, 4.27, bare 960/4096)`, top.noAggregateNumbers, top.stepperText.slice(0, 80));
  check(`${vp.name}: figure textual-equivalents disclosure is closed by default`, top.detailsClosed);
  check(`${vp.name}: built selective-batching callout is the final short version`, top.callout.found && top.callout.finalShort, JSON.stringify(top.callout));
  check(`${vp.name}: built selective-batching callout fits viewBox 720`, top.callout.found && top.callout.fits, JSON.stringify(top.callout));

  await page.screenshot({ path: path.join(OUT_DIR, `wf1-pilot-${vp.name}-first-screen.png`) });

  const fig = page.locator(FIG);
  await fig.scrollIntoViewIfNeeded();
  await page.waitForTimeout(150);
  await fig.screenshot({ path: path.join(OUT_DIR, `wf1-pilot-${vp.name}-iter3.png`) });

  const agg = page.locator('article.prose p', { hasText: 'aggregate 静态例' }).first();
  const aggText = await agg.textContent();
  const aggInFigure = await agg.evaluate((el) => !!el.closest('.fig-learning'));
  check(`${vp.name}: aggregate static example shows 960/4096≈23.4%`, /960/.test(aggText) && /4096/.test(aggText) && /23\.4/.test(aggText), aggText.slice(0, 120));
  check(`${vp.name}: aggregate example is static Markdown outside the stepper`, !aggInFigure);
  await agg.scrollIntoViewIfNeeded();
  await page.waitForTimeout(150);
  await page.screenshot({ path: path.join(OUT_DIR, `wf1-pilot-${vp.name}-aggregate-view.png`) });
  await agg.screenshot({ path: path.join(OUT_DIR, `wf1-pilot-${vp.name}-aggregate.png`) });
  await ctx.close();
}

for (const vp of [{ name: 'desktop', width: 1440, height: 900 }, { name: 'mobile', width: 390, height: 844 }]) {
  const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height }, reducedMotion: 'reduce' });
  const page = await ctx.newPage();
  await page.goto(PAGE_URL, { waitUntil: 'load' });
  await page.waitForTimeout(400);
  const r = await page.evaluate((sel) => {
    const fig = document.querySelector(sel);
    const play = fig.querySelector('[data-learning-action="play"]');
    fig.querySelector('[data-learning-action="next"]').click();
    return {
      playDisabled: play.disabled,
      activeAfterNext: fig.dataset.active,
      textStates: fig.querySelectorAll('[data-text-state]').length,
      svgAnimation: fig.querySelectorAll('animate, animateMotion, animateTransform').length,
    };
  }, FIG);
  check(`${vp.name}: reduced motion disables play`, r.playDisabled);
  check(`${vp.name}: reduced motion keeps manual switching`, r.activeAfterNext === 'iter-4', r.activeAfterNext);
  check(`${vp.name}: reduced motion keeps all 9 textual states`, r.textStates === 9, String(r.textStates));
  check(`${vp.name}: learning SVG has no SMIL animation`, r.svgAnimation === 0, String(r.svgAnimation));
  await page.locator(FIG).scrollIntoViewIfNeeded();
  await page.waitForTimeout(150);
  await page.locator(FIG).screenshot({ path: path.join(OUT_DIR, `wf1-pilot-${vp.name}-reduced.png`) });
  await ctx.close();
}

for (const vp of [{ name: 'desktop', width: 1440, height: 900 }, { name: 'mobile', width: 390, height: 844 }]) {
  const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height }, javaScriptEnabled: false });
  const page = await ctx.newPage();
  await page.goto(PAGE_URL, { waitUntil: 'load' });
  const screen = await page.evaluate((sel) => {
    const fig = document.querySelector(sel);
    const details = fig.querySelector('.fig-learning-equivalent');
    return {
      active: fig.dataset.active,
      open: details.open,
      visibleTextStates: [...details.querySelectorAll('[data-text-state]')].filter((n) => n.checkVisibility()).length,
      controlsVisible: fig.querySelector('[data-learning-controls]').checkVisibility(),
    };
  }, FIG);
  check(`${vp.name}: no-JS defaults to iter-3`, screen.active === 'iter-3' && screen.controlsVisible === false, JSON.stringify(screen));
  check(`${vp.name}: no-JS closed details hides textual states on screen`, screen.open === false && screen.visibleTextStates === 0, JSON.stringify(screen));
  await page.screenshot({ path: path.join(OUT_DIR, `wf1-pilot-${vp.name}-nojs-screen.png`) });
  await page.emulateMedia({ media: 'print' });
  const print = await page.evaluate((sel) => {
    const fig = document.querySelector(sel);
    const details = fig.querySelector('.fig-learning-equivalent');
    return {
      open: details.open,
      visibleTextStates: [...details.querySelectorAll('[data-text-state]')].filter((n) => n.checkVisibility()).length,
    };
  }, FIG);
  check(`${vp.name}: print from closed details exposes all 9 textual states`, print.open === false && print.visibleTextStates === 9, JSON.stringify(print));
  await page.locator(FIG).scrollIntoViewIfNeeded();
  await page.waitForTimeout(150);
  await page.locator(FIG).screenshot({ path: path.join(OUT_DIR, `wf1-pilot-${vp.name}-print-closed.png`) });
  await ctx.close();
}
}

try {
  await run();
} catch (error) {
  failures.push({ name: 'harness', detail: String(error?.stack ?? error).split('\n').slice(0, 3).join(' | ') });
  console.error(`[capture] FAIL harness: ${error?.message ?? error}`);
} finally {
  await browser.close();
  await new Promise((resolve) => server.close(resolve));
}
const report = { tool: 'qa-wf1-pilot-capture', route: ROUTE, buildOrderGuard: 'generated-mtime <= dist-mtime', viewports: [{ width: 1440, height: 900 }, { width: 390, height: 844 }], checks, failures, checkLog };
mkdirSync(path.dirname(outPath), { recursive: true });
writeFileSync(outPath, `${JSON.stringify(report, null, 2)}\n`);
console.log(`[capture] checks=${checks} failures=${failures.length}`);
console.log(`[capture] output → ${outPath}`);
process.exit(failures.length ? 1 : 0);
