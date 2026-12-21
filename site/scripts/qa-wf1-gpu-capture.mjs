// W-F1 GPU 6.3 FlashAttention pilot: reproducible rendered-evidence capture.
// Serves the built site (site/dist) under its GitHub-Pages base, then asserts and
// captures first screen, the default tile preset, all four tile presets, all five
// FA3 phase states, reduced motion, no-JS / closed-details print, and the built-page
// final callouts/text at desktop 1440x900 and mobile 390x844.
//
// Usage (repo root, fresh build required):
//   npm --prefix site run build:content && npm --prefix site run build
//   node site/scripts/qa-wf1-gpu-capture.mjs [--out=site/qa/wf1-gpu-capture.json]
//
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
const ROUTE = `${BASE}/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/`;
const TILE = '.fig-learning[data-learning-kind="parameters"]';
const FA3 = '.fig-learning[data-learning-kind="stepper"]';
const OUT_DIR = path.join(SITE, 'qa');
const args = process.argv.slice(2);
const outArg = args.find((arg) => arg.startsWith('--out='));
const outPath = outArg ? path.resolve(process.cwd(), outArg.slice('--out='.length)) : path.join(OUT_DIR, 'wf1-gpu-capture.json');
const BUILT_HTML = path.join(DIST, 'gpu/06-low-precision-attention-kernels/03-flashattention-kernel/index.html');
const GENERATED_MD = path.join(SITE, 'src/generated/chapters/gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md');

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

const TILE_STATES = [
  { id: 'tm64-tn64', size: ['T_M=64 · T_N=64', '64×64'], expect: ['48 KiB', '140 / 255', '余 115', '可行'] },
  { id: 'tm128-tn64', size: ['T_M=128 · T_N=64', '128×64'], expect: ['64 KiB', '252 / 255', '余 3', 'R_aux=28', '可行'] },
  { id: 'tm192-tn64', size: ['T_M=192 · T_N=64', '192×64'], expect: ['80 KiB', '364 / 255', '超限 109', '不可行'] },
  { id: 'tm128-tn128', size: ['T_M=128 · T_N=128', '128×128'], expect: ['96 KiB', '348 / 255', '超限 93', '不可行'] },
];
const FA3_STATES = [
  { id: 'serial', expect: ['559.6 ns', '1119.0 ns', '66.7%', '74.8%', '本教学设定', '外部报告', '空闲'] },
  { id: 'wg1-softmax', expect: ['559.6 ns', '1119.0 ns', '66.7%', '74.8%', 'softmax(n)', 'S+PV(n)'] },
  { id: 'wg2-softmax', expect: ['559.6 ns', '1119.0 ns', '66.7%', '74.8%', 'softmax(n)', 'S+PV(n)'] },
  { id: 'next-tile', expect: ['S-GEMM(n)+PV-GEMM(n+1)', 'softmax(n)', 'IntraWGOverlap', 'wg_wait=-1'] },
  { id: 'summary', expect: ['66.7%', '74.8%', '对照非新测量', 'IntraWGOverlap'] },
];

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

const firstScreen = (viewportName, m) => {
  check(`${viewportName}: h1, hook and §1 h2 visible on first screen`, m.h1Visible && m.hookVisible && m.h2Visible, JSON.stringify(m));
  check(`${viewportName}: first paragraph begins on first screen`, m.firstParagraphVisible, JSON.stringify(m));
  check(`${viewportName}: at least two complete prose sentences visible on first screen`, m.completeSentences >= 2, JSON.stringify({ count: m.completeSentences, sentences: m.firstTwoSentences }));
  check(`${viewportName}: no horizontal document overflow`, m.hOverflow <= 1, String(m.hOverflow));
  check(`${viewportName}: both interactive figures present (one parameters + one stepper)`, m.figures === 2 && m.parameters === 1 && m.stepper === 1, JSON.stringify(m));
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

const report = {
  tool: 'qa-wf1-gpu-capture',
  route: ROUTE,
  buildOrderGuard: 'generated-mtime <= dist-mtime',
  viewports: [{ width: 1440, height: 900 }, { width: 390, height: 844 }],
  captures: [],
  checks: 0,
  failures,
  checkLog,
};

async function run() {
  for (const vp of [{ name: 'desktop', width: 1440, height: 900 }, { name: 'mobile', width: 390, height: 844 }]) {
    const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height }, reducedMotion: 'no-preference' });
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', (error) => errors.push(String(error)));
    page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
    await page.goto(PAGE_URL, { waitUntil: 'load' });
    await page.waitForTimeout(500);

    const top = await page.evaluate(() => {
      const art = document.querySelector('article.prose');
      const box = (el) => { const r = el?.getBoundingClientRect(); return !!r && r.height > 0 && r.top < innerHeight && r.bottom > 0; };
      const h2 = art.querySelector('h2');
      const paras = [...art.querySelectorAll('p')].filter((p) => !p.closest('details'));
      const firstP = paras[0];
      const pRect = firstP?.getBoundingClientRect();
      // Count complete 。-terminated sentences whose full range is inside the viewport.
      const sentenceEnds = [];
      if (firstP) {
        const walker = document.createTreeWalker(firstP, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) {
          const text = node.nodeValue ?? '';
          for (let i = 0; i < text.length; i += 1) {
            if (text[i] !== '。') continue;
            const range = document.createRange();
            range.setStart(firstP, 0);
            range.setEnd(node, i + 1);
            const rect = range.getBoundingClientRect();
            if (rect.height > 0 && rect.top >= 0 && rect.bottom <= innerHeight) {
              sentenceEnds.push({ end: text.slice(Math.max(0, i - 12), i + 1), bottom: Math.round(rect.bottom) });
            }
          }
        }
      }
      return {
        h1Visible: box(document.querySelector('h1')),
        hookVisible: box(document.querySelector('.ch-hook')),
        h2Visible: box(h2),
        h2Top: h2 ? Math.round(h2.getBoundingClientRect().top) : null,
        firstParagraphVisible: !!pRect && pRect.height > 0 && pRect.top < innerHeight && pRect.bottom > 0,
        firstParagraphFull: !!pRect && pRect.top >= 0 && pRect.bottom <= innerHeight,
        firstParagraphTop: pRect ? Math.round(pRect.top) : null,
        firstParagraphBottom: pRect ? Math.round(pRect.bottom) : null,
        firstParagraphText: firstP?.textContent.trim().slice(0, 40) ?? '',
        completeSentences: sentenceEnds.length,
        firstTwoSentences: sentenceEnds.slice(0, 2),
        hOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        figures: document.querySelectorAll('.fig-learning').length,
        parameters: document.querySelectorAll('.fig-learning[data-learning-kind="parameters"]').length,
        stepper: document.querySelectorAll('.fig-learning[data-learning-kind="stepper"]').length,
      };
    });
    firstScreen(vp.name, top);
    const screenshot = path.join(OUT_DIR, `wf1-gpu-new-${vp.name}-first-screen.png`);
    await page.screenshot({ path: screenshot });

    const panelText = (selector, state, layout) => page.locator(`${selector} [data-state="${state}"][data-layout="${layout}"]`).textContent();

    const tileDefault = await page.evaluate((sel) => {
      const fig = document.querySelector(sel);
      const visible = fig.querySelector(`[data-state="${fig.dataset.active}"][data-layout="${innerWidth <= 640 ? 'mobile' : 'desktop'}"]`);
      const summary = fig.querySelector('[data-learning-summary]')?.textContent ?? '';
      const tag = fig.querySelector('.fig-tag')?.textContent.trim() ?? '';
      const question = fig.querySelector('.fig-learning-question')?.textContent.trim() ?? '';
      return { active: fig.dataset.active, text: visible.textContent, summary, tag, question };
    }, TILE);
    check(`${vp.name}: default tile is book preset tm128-tn64`, tileDefault.active === 'tm128-tn64', tileDefault.active);
    check(`${vp.name}: default tile text shows 128×64 / 64 KiB / 252 / 余 3 / R_aux=28`,
      (tileDefault.text.includes('T_M=128 · T_N=64') || tileDefault.text.includes('128×64'))
      && ['64 KiB', '252 / 255', '余 3', 'R_aux=28'].every((s) => tileDefault.text.includes(s))
      && ['64 KiB', '252/255', '余 3'].every((s) => tileDefault.summary.includes(s)), tileDefault.text.slice(0, 140));
    check(`${vp.name}: tile fig-tag is state-neutral (no default-only numbers)`,
      /shared/.test(tileDefault.tag) && /register/.test(tileDefault.tag)
      && !/64\/227|252\/255|T_M=128|64 KiB|252/.test(tileDefault.tag), tileDefault.tag);
    check(`${vp.name}: default tile live summary carries its label exactly once`,
      tileDefault.summary.startsWith('T_M=128 · T_N=64（书默认）：')
      && tileDefault.summary.split('T_M=128 · T_N=64（书默认）').length - 1 === 1, tileDefault.summary.slice(0, 100));

    const fa3Default = await page.evaluate((sel) => {
      const fig = document.querySelector(sel);
      const visible = fig.querySelector(`[data-state="${fig.dataset.active}"][data-layout="${innerWidth <= 640 ? 'mobile' : 'desktop'}"]`);
      return { active: fig.dataset.active, text: visible.textContent, summary: fig.querySelector('[data-learning-summary]')?.textContent ?? '' };
    }, FA3);
    check(`${vp.name}: FA3 live summary carries its label exactly once`,
      fa3Default.summary.startsWith('pingpong 相位 A：WG1 做 softmax：')
      && fa3Default.summary.split('pingpong 相位 A：WG1 做 softmax').length - 1 === 1, fa3Default.summary.slice(0, 110));
    check(`${vp.name}: default FA3 state is wg1-softmax with timing text`, fa3Default.active === 'wg1-softmax'
      && ['559.6', '1119.0', '66.7', '74.8'].every((s) => fa3Default.text.includes(s)), JSON.stringify({ active: fa3Default.active, text: fa3Default.text.slice(0, 120) }));

    // All four tile presets on the real route.
    for (const state of TILE_STATES) {
      await page.locator(`${TILE} input[type="range"]`).fill(String(TILE_STATES.findIndex((s) => s.id === state.id)));
      await page.waitForTimeout(120);
      const text = await panelText(TILE, state.id, vp.name === 'mobile' ? 'mobile' : 'desktop');
      check(`${vp.name}: tile preset ${state.id} shows ${state.size.join(' | ')} / ${state.expect.join(' / ')}`,
        state.size.some((s) => text.includes(s)) && state.expect.every((s) => text.includes(s)), text.slice(0, 180));
      if (state.id === 'tm192-tn64') {
        const tag = await page.locator(`${TILE} .fig-tag`).textContent();
        check(`${vp.name}: non-default 192×64 tag no longer claims T_M=128 / 64 KiB / 252`,
          !/64\/227|252\/255|T_M=128|64 KiB|252/.test(tag) && /shared/.test(tag) && /register/.test(tag), tag);
      }
      await page.locator(TILE).evaluate((el) => el.scrollIntoView({ block: 'center' }));
      await page.locator(`${TILE} .fig-body`).screenshot({ path: path.join(OUT_DIR, `wf1-gpu-capture-${vp.name}-tile-${state.id}.png`) });
    }
    await page.locator(`${TILE} [data-learning-action="reset"]`).click();
    const tileReset = await page.evaluate((sel) => {
      const fig = document.querySelector(sel);
      return { active: fig.dataset.active, tag: fig.querySelector('.fig-tag')?.textContent ?? '', summary: fig.querySelector('[data-learning-summary]')?.textContent ?? '' };
    }, TILE);
    check(`${vp.name}: tile reset restores default state/summary and keeps the neutral tag`,
      tileReset.active === 'tm128-tn64'
      && /64 KiB/.test(tileReset.summary)
      && tileReset.summary.split('T_M=128 · T_N=64（书默认）').length - 1 === 1
      && !/64\/227|252\/255|T_M=128|64 KiB|252/.test(tileReset.tag), JSON.stringify(tileReset).slice(0, 180));

    // All five FA3 states on the real route.
    for (let i = 0; i < FA3_STATES.length; i += 1) {
      const state = FA3_STATES[i];
      await page.locator(`${FA3} input[type="range"]`).fill(String(i));
      await page.waitForTimeout(120);
      const text = await panelText(FA3, state.id, vp.name === 'mobile' ? 'mobile' : 'desktop');
      check(`${vp.name}: FA3 state ${state.id} shows ${state.expect.join(' / ')}`,
        state.expect.every((s) => text.includes(s)), text.slice(0, 200));
      await page.locator(FA3).evaluate((el) => el.scrollIntoView({ block: 'center' }));
      await page.locator(`${FA3} .fig-body`).screenshot({ path: path.join(OUT_DIR, `wf1-gpu-capture-${vp.name}-fa3-${state.id}.png`) });
    }
    await page.locator(`${FA3} [data-learning-action="reset"]`).click();
    const summary = await page.locator(`${FA3} [data-learning-summary]`).textContent();
    check(`${vp.name}: reset restores wg1-softmax live summary`, (await page.locator(FA3).getAttribute('data-active')) === 'wg1-softmax' && summary.includes('559.6'), summary.slice(0, 100));

    report.captures.push({ viewport: { ...vp }, firstScreen: top, firstScreenScreenshot: screenshot, errors });
    check(`${vp.name}: no page/console errors`, errors.length === 0, errors.join(' | '));
    await ctx.close();
  }

  // Reduced motion: still frames, manual switching retained.
  const reduced = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
  const reducedPage = await reduced.newPage();
  const reducedErrors = [];
  reducedPage.on('pageerror', (error) => reducedErrors.push(String(error)));
  reducedPage.on('console', (msg) => { if (msg.type() === 'error') reducedErrors.push(msg.text()); });
  await reducedPage.goto(PAGE_URL, { waitUntil: 'load' });
  const reducedState = await reducedPage.evaluate(({ tile, fa3 }) => {
    const t = document.querySelector(tile);
    const s = document.querySelector(fa3);
    const play = s.querySelector('[data-learning-action="play"]');
    return {
      tileHasPlay: !!t.querySelector('[data-learning-action="play"]'),
      fa3PlayDisabled: play.disabled,
      fa3Active: s.dataset.active,
      tileTextStates: t.querySelectorAll('[data-text-state]').length,
      fa3TextStates: s.querySelectorAll('[data-text-state]').length,
      smil: t.querySelectorAll('animate, animateMotion, animateTransform, set').length + s.querySelectorAll('animate, animateMotion, animateTransform, set').length,
    };
  }, { tile: TILE, fa3: FA3 });
  check('reduced-motion: tile has no play control and 4 text states', !reducedState.tileHasPlay && reducedState.tileTextStates === 4, JSON.stringify(reducedState));
  check('reduced-motion: FA3 play disabled but 5 text states and manual next works',
    reducedState.fa3PlayDisabled && reducedState.fa3TextStates === 5, JSON.stringify(reducedState));
  await reducedPage.locator(`${FA3} [data-learning-action="next"]`).click();
  check('reduced-motion: manual next advances to wg2-softmax', (await reducedPage.locator(FA3).getAttribute('data-active')) === 'wg2-softmax');
  check('reduced-motion: no SMIL animation in either figure', reducedState.smil === 0, String(reducedState.smil));
  await reducedPage.locator(FA3).evaluate((el) => el.scrollIntoView({ block: 'center' }));
  await reducedPage.locator(FA3).screenshot({ path: path.join(OUT_DIR, 'wf1-gpu-new-reduced.png') });
  check('reduced-motion: no page/console errors', reducedErrors.length === 0, reducedErrors.join(' | '));
  await reduced.close();

  // No-JS closed details on screen; print media exposes every textual state.
  const nojs = await browser.newContext({ viewport: { width: 390, height: 844 }, javaScriptEnabled: false });
  const nojsPage = await nojs.newPage();
  await nojsPage.goto(PAGE_URL, { waitUntil: 'load' });
  const nojsScreen = await nojsPage.evaluate(({ tile, fa3 }) => {
    const state = (sel) => {
      const fig = document.querySelector(sel);
      const details = fig.querySelector('.fig-learning-equivalent');
      return {
        active: fig.dataset.active,
        open: details.open,
        visibleText: [...details.querySelectorAll('[data-text-state]')].filter((n) => n.checkVisibility()).length,
        controlsHidden: !fig.querySelector('[data-learning-controls]').checkVisibility(),
        mobileVisible: fig.querySelector(`[data-state="${fig.dataset.active}"][data-layout="mobile"]`)?.checkVisibility() ?? false,
      };
    };
    return { tile: state(tile), fa3: state(fa3) };
  }, { tile: TILE, fa3: FA3 });
  check('no-JS: closed details hide all textual states on screen (tile 0, FA3 0)',
    nojsScreen.tile.open === false && nojsScreen.tile.visibleText === 0
    && nojsScreen.fa3.open === false && nojsScreen.fa3.visibleText === 0, JSON.stringify(nojsScreen));
  check('no-JS: controls hidden, defaults preserved, mobile pre-renders selected',
    nojsScreen.tile.controlsHidden && nojsScreen.fa3.controlsHidden
    && nojsScreen.tile.active === 'tm128-tn64' && nojsScreen.fa3.active === 'wg1-softmax'
    && nojsScreen.tile.mobileVisible && nojsScreen.fa3.mobileVisible, JSON.stringify(nojsScreen));
  await nojsPage.screenshot({ path: path.join(OUT_DIR, 'wf1-gpu-new-nojs-screen.png') });
  await nojsPage.emulateMedia({ media: 'print' });
  const nojsPrint = await nojsPage.evaluate(({ tile, fa3 }) => {
    const state = (sel) => {
      const fig = document.querySelector(sel);
      const details = fig.querySelector('.fig-learning-equivalent');
      return {
        open: details.open,
        visibleText: [...details.querySelectorAll('[data-text-state]')].filter((n) => n.checkVisibility()).length,
      };
    };
    return { tile: state(tile), fa3: state(fa3) };
  }, { tile: TILE, fa3: FA3 });
  check('no-JS print from closed details exposes all 4 tile + all 5 FA3 textual states',
    nojsPrint.tile.open === false && nojsPrint.tile.visibleText === 4
    && nojsPrint.fa3.open === false && nojsPrint.fa3.visibleText === 5, JSON.stringify(nojsPrint));
  await nojsPage.locator(TILE).scrollIntoViewIfNeeded();
  await nojsPage.waitForTimeout(150);
  await nojsPage.locator(TILE).screenshot({ path: path.join(OUT_DIR, 'wf1-gpu-new-print-tile-closed.png') });
  await nojsPage.locator(FA3).scrollIntoViewIfNeeded();
  await nojsPage.waitForTimeout(150);
  await nojsPage.locator(FA3).screenshot({ path: path.join(OUT_DIR, 'wf1-gpu-new-print-fa3-closed.png') });
  await nojs.close();

  // Built-page final callouts/text, read from the actual dist HTML.
  const html = readFileSync(BUILT_HTML, 'utf8');
  const canonical = (html.match(/S-GEMM\(n\)\+PV-GEMM\(n\+1\)/g) ?? []).length;
  const swapped = (html.match(/S-GEMM\(n\+1\)\+PV-GEMM\(n\)/g) ?? []).length;
  check('built page: canonical FA3 pairing present, swapped indexing absent', canonical > 0 && swapped === 0, JSON.stringify({ canonical, swapped }));
  const TILE_ANCHOR = '06-low-precision-attention-kernels/03-flashattention-kernel#sig-tile 预算：shared 松（64/227 KB）/ register 紧（252/255）→ T_M=128';
  const FA3_ANCHOR = '06-low-precision-attention-kernels/03-flashattention-kernel#sig-FA3 pingpong：WG 间 TC/SFU 相位交错 —— 串行天花板 66.7% < 74.8%';
  check('built page: legacy tile and FA3 data-fig anchors are byte-exact',
    html.includes(`data-fig="${TILE_ANCHOR}"`) && html.includes(`data-fig="${FA3_ANCHOR}"`), JSON.stringify({ TILE_ANCHOR, FA3_ANCHOR }));
  check('built page: tile and FA3 questions/titles are the final copy',
    html.includes('增大 tile 会先撞哪条资源上限？')
    && html.includes('为什么串行执行到不了报告的 74.8%？')
    && html.includes('tile 预算：Q/K/V shared 三份与每线程 register 两条上限')
    && html.includes('本教学设定串行上限 66.7% &#x3C; 外部报告 74.8%'), 'final callout copy');
  for (const token of ['64 KiB', '252 / 255', '559.6', '1119.0', '66.7%', '74.8%', '对照，非新测量']) {
    check(`built page: final text contains ${token}`, html.includes(token));
  }
  check('built page: stale default tag and overlap overclaims are absent',
    !html.includes('<span class="fig-tag">tile 预算：shared 松（64/227 KB）')
    && !html.includes('差额只能来自重叠')
    && !html.includes('H100 上 FA 的 util 天花板就是 2/3'), 'stale copy absent');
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
report.checks = checks;
report.failures = failures;
report.checkLog = checkLog;
mkdirSync(path.dirname(outPath), { recursive: true });
writeFileSync(outPath, `${JSON.stringify(report, null, 2)}\n`);
console.log(`[capture] checks=${checks} failures=${failures.length}`);
console.log(`[capture] output → ${outPath}`);
process.exit(failures.length ? 1 : 0);
