// W-F0 Task 6: real-browser gate for a dummy two-state learning figure.
// The fixture is generated in memory; no production chapter is migrated.
import { chromium } from 'playwright';
import { build } from 'esbuild';
import { createServer } from 'node:http';
import { readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { emitLearningFigure } from './lib/learning-figure.mjs';
import { renderRegisteredFigure } from './lib/figure-routing.mjs';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const args = process.argv.slice(2);
const outArg = args.find((arg) => arg.startsWith('--out='));
const failures = [];
let checks = 0;
function check(phase, name, ok, detail = '') {
  checks += 1;
  if (ok) console.log(`[learning] ok ${phase}/${name}`);
  else {
    failures.push({ phase, name, detail });
    console.error(`[learning] FAIL ${phase}/${name}${detail ? `: ${detail}` : ''}`);
  }
}

// ---- W-F1 Task 2: real-route gate for the inference continuous-batching pilot ----
// Serves the built site (site/dist) under its GitHub-Pages base and exercises the
// upgraded mini-only learning figure on the actual chapter route. The dummy fixture
// flow below remains the default when --route is absent.
const routeArg = args.find((arg) => arg.startsWith('--route='));

async function runRouteChecks(route) {
  const BASE = '/ai-infra-primer';
  const dist = path.join(SITE, 'dist');
  if (!route.startsWith(BASE)) {
    console.error(`[learning] --route must start with ${BASE}; got ${route}`);
    process.exit(2);
  }
  const rel = route.slice(BASE.length);
  const entry = path.join(dist, rel, 'index.html');
  if (!existsSync(entry)) {
    console.error(`[learning] NOT VERIFIED: built route missing (${entry}). Run \`npm --prefix site run build:content && npm --prefix site run build\` first.`);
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
    const file = path.normalize(path.join(dist, p));
    if (!file.startsWith(dist)) { response.writeHead(403); response.end(); return; }
    let body;
    try { body = readFileSync(file); } catch { response.writeHead(404); response.end('not found'); return; }
    response.writeHead(200, { 'content-type': MIME[path.extname(file)] ?? 'application/octet-stream' });
    response.end(body);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const url = `http://127.0.0.1:${server.address().port}${route}`;

  let browser;
  try {
    browser = await chromium.launch({ channel: 'chrome' });
  } catch (error) {
    console.error(`[learning] NOT VERIFIED: Chrome unavailable — ${error.message.split('\n')[0]}`);
    server.close();
    process.exit(2);
  }
  const pageErrors = [];
  const consoleErrors = [];
  const observe = (page) => {
    page.on('pageerror', (error) => pageErrors.push(String(error)));
    page.on('console', (message) => { if (message.type() === 'error') consoleErrors.push(message.text()); });
  };
  const FIG = '.fig-learning[data-learning-kind="stepper"]';
  const active = (page) => page.locator(FIG).getAttribute('data-active');
  const playBtn = (page) => page.locator(`${FIG} [data-learning-action="play"]`);
  const range = (page) => page.locator(`${FIG} input[type="range"]`);
  const click = (page, action) => page.locator(`${FIG} [data-learning-action="${action}"]`).click();
  const STATES = ['iter-0', 'iter-1', 'iter-2', 'iter-3', 'iter-4', 'iter-5', 'iter-6', 'iter-7', 'iter-8'];

  mkdirSync(path.join(SITE, 'qa'), { recursive: true });
  try {
    // A: desktop default, controls, keyboard, boundaries, playback, no aggregate leakage.
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'no-preference' });
    const page = await context.newPage();
    observe(page);
    await page.goto(url, { waitUntil: 'load' });
    await page.waitForTimeout(600);
    check('A', 'exactly one learning stepper on the pilot route', await page.locator(FIG).count() === 1);
    check('A', 'default is iteration 3 with no autoplay', await active(page) === 'iter-3' && (await playBtn(page).textContent()) === '播放');
    check('A', 'controls opt in only with JS', await page.locator(`${FIG} [data-learning-controls]`).isVisible());
    check('A', '9 states × 2 layouts pre-rendered', await page.locator(`${FIG} .fig-learning-state`).count() === 18);
    check('A', 'initial desktop panel visible, later hidden',
      await page.locator(`${FIG} [data-state="iter-3"][data-layout="desktop"]`).isVisible()
      && !(await page.locator(`${FIG} [data-state="iter-8"][data-layout="desktop"]`).isVisible()));
    const heading = await page.locator(FIG).evaluate((figure) => {
      const tag = figure.querySelector('.fig-tag').getBoundingClientRect();
      const question = figure.querySelector('.fig-learning-question').getBoundingClientRect();
      return { tagBottom: tag.bottom, questionTop: question.top };
    });
    check('A', 'figure tag and question do not overlap', heading.tagBottom <= heading.questionTop, JSON.stringify(heading));
    await click(page, 'next');
    check('A', 'next advances to iter-4', await active(page) === 'iter-4');
    await click(page, 'previous');
    check('A', 'previous returns to iter-3', await active(page) === 'iter-3');
    check('A', 'reset control is labelled 回到默认', (await page.locator(`${FIG} [data-learning-action="reset"]`).textContent()).trim() === '回到默认');
    await click(page, 'reset');
    check('A', 'reset restores iter-3 default', await active(page) === 'iter-3');
    await range(page).focus();
    await page.keyboard.press('End');
    check('A', 'End selects iter-8', await active(page) === 'iter-8');
    check('A', 'iter-8 next disabled (upper boundary)', await page.locator(`${FIG} [data-learning-action="next"]`).isDisabled());
    check('A', 'iter-8 shows mini static accounting 17/32',
      (await page.locator(`${FIG} [data-state="iter-8"][data-layout="desktop"]`).textContent()).includes('17/32'));
    await page.keyboard.press('Home');
    check('A', 'Home selects iter-0', await active(page) === 'iter-0');
    check('A', 'iter-0 previous disabled (lower boundary)', await page.locator(`${FIG} [data-learning-action="previous"]`).isDisabled());
    await page.keyboard.press('ArrowRight');
    check('A', 'ArrowRight selects iter-1', await active(page) === 'iter-1');
    await page.keyboard.press('ArrowLeft');
    check('A', 'ArrowLeft selects iter-0', await active(page) === 'iter-0');
    await click(page, 'reset');
    await playBtn(page).click();
    await page.waitForTimeout(100);
    await playBtn(page).click();
    const paused = await active(page);
    await page.waitForTimeout(1150);
    check('A', 'play then pause stops advancement', paused === 'iter-3' && await active(page) === 'iter-3' && (await playBtn(page).textContent()) === '播放');
    await playBtn(page).click();
    await page.waitForFunction((sel) => document.querySelector(sel).dataset.active === 'iter-8', FIG, { timeout: 8000 });
    await page.waitForFunction((sel) => document.querySelector(`${sel} [data-learning-action="play"]`).textContent === '播放', FIG, { timeout: 3000 });
    check('A', 'play advances and stops at iter-8', await active(page) === 'iter-8');
    const figText = await page.locator(FIG).textContent();
    check('A', 'no visible aggregate 23.4 / 960 / 4096 in the stepper', !/23\.4|960\s*\/\s*4096/.test(figText));
    await page.screenshot({ path: path.join(SITE, 'qa/wf1-pilot-desktop.png'), fullPage: false });

    // B: offscreen playback pauses.
    await click(page, 'reset');
    await playBtn(page).click();
    await page.evaluate(() => scrollTo(0, document.body.scrollHeight));
    await page.waitForFunction((sel) => document.querySelector(`${sel} [data-learning-action="play"]`).textContent === '播放', FIG, { timeout: 2500 });
    const offscreen = await active(page);
    await page.waitForTimeout(1150);
    check('B', 'offscreen playback pauses without hidden advancement', await active(page) === offscreen && (await playBtn(page).textContent()) === '播放');
    await context.close();

    // C: reduced motion disables play but keeps manual states and all text.
    const reduced = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
    const reducedPage = await reduced.newPage();
    observe(reducedPage);
    await reducedPage.goto(url, { waitUntil: 'load' });
    check('C', 'reduced-motion disables play', await playBtn(reducedPage).isDisabled());
    await click(reducedPage, 'next');
    check('C', 'reduced-motion keeps manual switching', await active(reducedPage) === 'iter-4');
    await reducedPage.locator(`${FIG} .fig-learning-equivalent > summary`).click();
    check('C', 'reduced-motion retains all 9 textual states', await reducedPage.locator(`${FIG} [data-text-state]`).count() === 9);
    await reduced.close();

    // D: 390px mobile pre-render, font floor, overflow, duplicate IDs.
    const mobile = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'no-preference' });
    const mobilePage = await mobile.newPage();
    observe(mobilePage);
    await mobilePage.goto(url, { waitUntil: 'load' });
    const layout = await mobilePage.evaluate((sel) => {
      const figure = document.querySelector(sel);
      const body = figure.querySelector('.fig-body');
      const visibleSvg = figure.querySelector('[data-state="iter-3"][data-layout="mobile"] .fig-svg');
      const text = [...visibleSvg.querySelectorAll('text')];
      const scale = visibleSvg.getBoundingClientRect().width / visibleSvg.viewBox.baseVal.width;
      const ids = [...document.querySelectorAll('[id]')].map((element) => element.id);
      return {
        mobileVisible: visibleSvg.checkVisibility(),
        desktopHidden: !figure.querySelector('[data-state="iter-3"][data-layout="desktop"]').checkVisibility(),
        figureOverflow: body.scrollWidth - body.clientWidth,
        documentOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        minEffectiveFont: Math.min(...text.map((node) => parseFloat(getComputedStyle(node).fontSize) * scale)),
        compressedText: figure.querySelectorAll('[textLength],[lengthAdjust]').length,
        duplicateIds: ids.length - new Set(ids).size,
      };
    }, FIG);
    check('D', '390px selects pre-rendered mobile SVG', layout.mobileVisible && layout.desktopHidden, JSON.stringify(layout));
    check('D', '390px learning figure has no horizontal scroll', layout.figureOverflow <= 1 && layout.documentOverflow <= 1, JSON.stringify(layout));
    check('D', 'effective rendered font is at least 11px', layout.minEffectiveFont >= 11, `min=${layout.minEffectiveFont}`);
    check('D', 'no secondary horizontal compression', layout.compressedText === 0);
    check('D', 'dual pre-render creates no duplicate DOM IDs', layout.duplicateIds === 0);
    await mobilePage.screenshot({ path: path.join(SITE, 'qa/wf1-pilot-mobile-390.png'), fullPage: false });
    await mobile.close();

    // E: no-JS initial state, details, print equivalence.
    const nojs = await browser.newContext({ viewport: { width: 390, height: 844 }, javaScriptEnabled: false });
    const nojsPage = await nojs.newPage();
    await nojsPage.goto(url, { waitUntil: 'load' });
    // Print-from-closed-details on the real pilot route: screen hides the textual states,
    // print media exposes them while the <details> element itself stays closed (CSS-only).
    const closedScreen = await nojsPage.evaluate((sel) => {
      const details = document.querySelector(`${sel} .fig-learning-equivalent`);
      return {
        open: details.open,
        visibleText: [...details.querySelectorAll('[data-text-state]')].filter((node) => node.checkVisibility()).length,
      };
    }, FIG);
    check('E', 'real-route closed details hides textual states on screen', closedScreen.open === false && closedScreen.visibleText === 0, JSON.stringify(closedScreen));
    await nojsPage.emulateMedia({ media: 'print' });
    const printClosed = await nojsPage.evaluate((sel) => {
      const details = document.querySelector(`${sel} .fig-learning-equivalent`);
      return {
        open: details.open,
        visibleText: [...details.querySelectorAll('[data-text-state]')].filter((node) => node.checkVisibility()).length,
        activeSvgVisible: document.querySelector(`${sel} [data-state="iter-3"][data-layout="mobile"]`).checkVisibility(),
      };
    }, FIG);
    check('E', 'real-route print from closed details exposes all 9 textual states', printClosed.open === false && printClosed.visibleText === 9 && printClosed.activeSvgVisible, JSON.stringify(printClosed));
    await nojsPage.emulateMedia({ media: 'screen' });
    const nojsState = await nojsPage.evaluate((sel) => {
      const figure = document.querySelector(sel);
      const details = figure.querySelector('.fig-learning-equivalent');
      details.open = true;
      return {
        active: figure.dataset.active,
        mobileVisible: figure.querySelector('[data-state="iter-3"][data-layout="mobile"]').checkVisibility(),
        laterHidden: !figure.querySelector('[data-state="iter-8"][data-layout="mobile"]').checkVisibility(),
        controlsHidden: !figure.querySelector('[data-learning-controls]').checkVisibility(),
        textStates: [...details.querySelectorAll('[data-text-state]')].filter((node) => node.checkVisibility()).length,
      };
    }, FIG);
    check('E', 'no-JS shows initial mobile iter-3 and hides later SVG', nojsState.active === 'iter-3' && nojsState.mobileVisible && nojsState.laterHidden, JSON.stringify(nojsState));
    check('E', 'no-JS controls hidden and all 9 text states reachable', nojsState.controlsHidden && nojsState.textStates === 9, JSON.stringify(nojsState));
    await nojsPage.emulateMedia({ media: 'print' });
    await nojsPage.waitForFunction((sel) => [...document.querySelectorAll(`${sel} [data-text-state]`)].filter((node) => node.checkVisibility()).length === 9, FIG, { timeout: 3000 });
    const openedPrint = await nojsPage.evaluate((sel) => {
      const details = document.querySelector(`${sel} .fig-learning-equivalent`);
      return { open: details.open, visibleText: [...details.querySelectorAll('[data-text-state]')].filter((node) => node.checkVisibility()).length };
    }, FIG);
    check('E', 'no-JS print exposes all 9 textual states (details opened)', openedPrint.open === true && openedPrint.visibleText === 9, JSON.stringify(openedPrint));
    await nojsPage.emulateMedia({ media: 'screen' });
    await nojsPage.setViewportSize({ width: 1440, height: 900 });
    const nojsDesktop = await nojsPage.evaluate((sel) => {
      const figure = document.querySelector(sel);
      return {
        desktopVisible: figure.querySelector('[data-state="iter-3"][data-layout="desktop"]').checkVisibility(),
        mobileHidden: !figure.querySelector('[data-state="iter-3"][data-layout="mobile"]').checkVisibility(),
      };
    }, FIG);
    check('E', 'no-JS desktop selects the desktop pre-render', nojsDesktop.desktopVisible && nojsDesktop.mobileHidden, JSON.stringify(nojsDesktop));
    await nojs.close();

    // F: dark semantic tokens.
    const dark = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: 'dark', reducedMotion: 'reduce' });
    const darkPage = await dark.newPage();
    observe(darkPage);
    await darkPage.goto(url, { waitUntil: 'load' });
    const darkInk = await darkPage.evaluate((sel) => getComputedStyle(document.querySelector(sel)).getPropertyValue('--fig-ink').trim(), FIG);
    check('F', 'dark mode inherits independently selected figure tokens', darkInk === '#f5f5f7', darkInk);
    await dark.close();
  } catch (error) {
    check('Z', 'browser flow completes', false, error.stack?.split('\n').slice(0, 3).join(' | ') ?? String(error));
  } finally {
    await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }

  check('Z', 'no uncaught page errors', pageErrors.length === 0, pageErrors.join(' | '));
  check('Z', 'no console errors', consoleErrors.length === 0, consoleErrors.join(' | '));
  const report = { tool: 'qa-learning-figure', fixture: 'real-route', route, url, checks, failures, pageErrors, consoleErrors };
  if (outArg) {
    const out = path.resolve(process.cwd(), outArg.slice('--out='.length));
    mkdirSync(path.dirname(out), { recursive: true });
    writeFileSync(out, `${JSON.stringify(report, null, 2)}\n`);
    console.log(`[learning] output → ${out}`);
  }
  console.log(`[learning] checks=${checks} failures=${failures.length} route=${route}`);
  process.exit(failures.length ? 1 : 0);
}

if (routeArg) {
  await runRouteChecks(routeArg.slice('--route='.length));
}

function dummyFigure(kind = 'stepper') {
  const states = [
    { id: 'start', label: '第一步', summary: '计数为一', value: 1 },
    { id: 'end', label: '第二步', summary: '计数为二', value: 2 },
  ];
  const learning = {
    kind,
    initial: 'start',
    question: '下一步计数是多少？',
    states: () => states.map(({ id, label, summary, value }) => ({ id, label, summary, values: [['计数', String(value)]] })),
    compute(stateId) {
      const state = states.find((item) => item.id === stateId);
      if (!state) throw new Error(`unknown dummy state: ${stateId}`);
      return { id: state.id, count: state.value };
    },
  };
  return {
    title: kind === 'stepper' ? '两态步骤图' : '两态参数图',
    learning,
    svg(options = {}) {
      const layout = options.layout ?? 'desktop';
      const state = options.state ?? learning.initial;
      const { count } = learning.compute(state);
      const width = layout === 'mobile' ? 320 : 640;
      return `<svg class="fig-svg" viewBox="0 0 ${width} 120" role="img" aria-label="${layout} ${state}" xmlns="http://www.w3.org/2000/svg">` +
        '<defs><linearGradient id="shared-gradient"><stop stop-color="#0071e3"/></linearGradient></defs>' +
        `<rect width="${width}" height="120" fill="url(#shared-gradient)" opacity="0.12"/>` +
        `<text x="24" y="48" font-size="12" fill="var(--fig-ink)">${layout} ${state}: ${count}</text>` +
        `<text x="24" y="78" font-size="12" fill="var(--fig-ink-soft)">${state === 'start' ? '初始静态状态' : '手动切换后的状态'}</text>` +
        `<circle data-signature-probe class="sig-flow sig-cell sig-cell-text sig-bar sig-rotor sig-diag sig-step sig-dashflow" cx="${width - 24}" cy="90" r="6" fill="var(--fig-pulse-b)"/>` +
        '</svg>';
    },
  };
}

function animatedDummyFigure() {
  const figure = dummyFigure();
  const staticSvg = figure.svg;
  figure.svg = (options = {}) => staticSvg(options).replace(
    '</svg>',
    '<circle class="sig-flow" r="3"><animateMotion dur="1s" path="M 0 0 L 10 10"/></circle></svg>',
  );
  return figure;
}

let animatedRejected = false;
try {
  emitLearningFigure({ figure: animatedDummyFigure(), dataFig: 'fixture#animated', recolor: (svg) => svg });
} catch (error) {
  animatedRejected = /SMIL animation.*learning SVG/i.test(String(error));
}
check('build', 'animated dummy is rejected before browser runtime', animatedRejected);

const stepperHtml = emitLearningFigure({ figure: dummyFigure(), dataFig: 'fixture#stepper', recolor: (svg) => svg });
const parameterHtml = emitLearningFigure({ figure: dummyFigure('parameters'), dataFig: 'fixture#parameters', recolor: (svg) => svg });
const legacyHtml = renderRegisteredFigure({
  title: 'Legacy compatibility',
  svg: () => '<svg class="fig-svg" viewBox="0 0 640 100" role="img" aria-label="legacy"><text x="20" y="50" font-size="12">legacy</text><circle data-legacy-signature-probe class="sig-step" cx="600" cy="50" r="6"/></svg>',
}, { dataFig: 'fixture#legacy', recolor: (svg) => svg });

const bundled = await build({
  stdin: {
    contents: "import { initChapterLearning, initLearningFigures } from './src/scripts/chapter-learning.ts';\ninitChapterLearning();\ninitLearningFigures();",
    resolveDir: SITE,
    sourcefile: 'qa-learning-entry.ts',
  },
  bundle: true,
  write: false,
  format: 'iife',
  target: 'es2020',
  logLevel: 'silent',
});
const runtime = bundled.outputFiles[0].text;
const css = [
  readFileSync(path.join(SITE, 'src/styles/tokens.css'), 'utf8'),
  readFileSync(path.join(SITE, 'src/styles/figure.css'), 'utf8'),
  `*,*::before,*::after{box-sizing:border-box}html,body{margin:0;overflow-x:clip;background:var(--bg-primary);color:var(--label);font-family:var(--font-sans)}
   :focus-visible{outline:2px solid var(--accent);outline-offset:2px}main{max-width:720px;margin:0 auto;padding:24px 16px}
   .fixture-spacer{height:140vh;display:grid;place-items:start center;padding-top:24px}.fixture-end{height:20vh}`,
].join('\n');
const documentHtml = `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Learning figure QA</title><style>${css}</style></head><body><main><h1>Learning figure fixture</h1>${stepperHtml}${parameterHtml}${legacyHtml}<div class="fixture-spacer">离屏区域</div><div class="fixture-end">结束</div></main><script>${runtime.replace(/<\/script/gi, '<\\/script')}</script></body></html>`;

const server = createServer((request, response) => {
  response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
  response.end(documentHtml);
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const address = server.address();
const url = `http://127.0.0.1:${address.port}/`;

let browser;
try {
  browser = await chromium.launch({ channel: 'chrome' });
} catch (error) {
  console.error(`[learning] NOT VERIFIED: Chrome unavailable — ${error.message.split('\n')[0]}`);
  server.close();
  process.exit(2);
}
const pageErrors = [];
const consoleErrors = [];
function observe(page) {
  page.on('pageerror', (error) => pageErrors.push(String(error)));
  page.on('console', (message) => { if (message.type() === 'error') consoleErrors.push(message.text()); });
}
const activeState = (page, kind = 'stepper') => page.locator(`[data-learning-kind="${kind}"]`).getAttribute('data-active');
const play = (page) => page.locator('[data-learning-kind="stepper"] [data-learning-action="play"]');
const range = (page, kind = 'stepper') => page.locator(`[data-learning-kind="${kind}"] input[type="range"]`);
const reset = async (page, kind = 'stepper') => {
  await page.locator(`[data-learning-kind="${kind}"] [data-learning-action="reset"]`).click();
};

mkdirSync(path.join(SITE, 'qa'), { recursive: true });
try {
  // A: desktop controls, keyboard, playback and reset.
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'no-preference' });
  const page = await context.newPage();
  observe(page);
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForTimeout(1150);
  check('A', 'no autoplay on load', await activeState(page) === 'start' && (await play(page).textContent()) === '播放');
  check('A', 'controls opt in only with JS', await page.locator('[data-learning-controls]').first().isVisible());
  await page.locator('[data-learning-kind="stepper"]').evaluate((figure) => figure.classList.add('in'));
  const signatureProbe = await page.locator('[data-learning-kind="stepper"] [data-state="start"][data-layout="desktop"] [data-signature-probe]').evaluate((element) => {
    const style = getComputedStyle(element);
    return { animationName: style.animationName, opacity: style.opacity };
  });
  check('A', 'legacy signature selectors do not animate or hide learning SVG', signatureProbe.animationName === 'none' && signatureProbe.opacity === '1', JSON.stringify(signatureProbe));
  await page.locator('[data-fig="fixture#legacy"]').evaluate((figure) => figure.classList.add('in'));
  const legacySignatureAnimation = await page.locator('[data-legacy-signature-probe]').evaluate((element) => getComputedStyle(element).animationName);
  check('A', 'legacy signature figures retain their original animation path', legacySignatureAnimation === 'sig-pop', legacySignatureAnimation);
  const headingGeometry = await page.locator('[data-learning-kind="stepper"]').evaluate((figure) => {
    const tag = figure.querySelector('.fig-tag').getBoundingClientRect();
    const question = figure.querySelector('.fig-learning-question').getBoundingClientRect();
    return { tagBottom: tag.bottom, questionTop: question.top };
  });
  check('A', 'figure tag and question do not overlap', headingGeometry.tagBottom <= headingGeometry.questionTop, JSON.stringify(headingGeometry));
  await page.locator('[data-learning-kind="stepper"] [data-learning-action="next"]').click();
  check('A', 'next selects serialized second state', await activeState(page) === 'end');
  check('A', 'concise aria-live summary updates', (await page.locator('[data-learning-kind="stepper"] [data-learning-summary]').textContent()).includes('计数为二'));
  await page.locator('[data-learning-kind="stepper"] [data-learning-action="previous"]').click();
  check('A', 'previous returns to initial state', await activeState(page) === 'start');
  await range(page).focus();
  await page.keyboard.press('End');
  check('A', 'End selects last discrete state', await activeState(page) === 'end');
  await page.keyboard.press('ArrowLeft');
  check('A', 'ArrowLeft selects previous state', await activeState(page) === 'start');
  await page.keyboard.press('ArrowRight');
  check('A', 'ArrowRight selects next state', await activeState(page) === 'end');
  await page.keyboard.press('Home');
  check('A', 'Home selects first state', await activeState(page) === 'start');
  await range(page, 'parameters').focus();
  await page.keyboard.press('End');
  check('A', 'parameter range selects a discrete preset', await activeState(page, 'parameters') === 'end');
  await reset(page, 'parameters');
  check('A', 'parameter reset restores book preset', await activeState(page, 'parameters') === 'start');
  await reset(page);
  await play(page).click();
  await page.waitForTimeout(100);
  await play(page).click();
  const pausedState = await activeState(page);
  await page.waitForTimeout(1150);
  check('A', 'play then pause stops advancement', pausedState === 'start' && await activeState(page) === 'start' && (await play(page).textContent()) === '播放');
  await play(page).click();
  await page.waitForFunction(() => document.querySelector('[data-learning-kind="stepper"]').dataset.active === 'end', null, { timeout: 2500 });
  await page.waitForFunction(() => document.querySelector('[data-learning-kind="stepper"] [data-learning-action="play"]').textContent === '播放', null, { timeout: 2500 });
  check('A', 'play advances and stops at final state', await activeState(page) === 'end');
  await reset(page);
  check('A', 'stepper reset restores initial state', await activeState(page) === 'start');
  // Reset was mouse-clicked; Tab moves to the range through the real keyboard path,
  // which is the interaction that :focus-visible is intended to style.
  await page.keyboard.press('Tab');
  const focusVisible = await range(page).evaluate((element) => ({
    focused: document.activeElement === element,
    width: element.getBoundingClientRect().width,
    outline: getComputedStyle(element).outlineStyle,
  }));
  check('A', 'native control has visible focus and usable width', focusVisible.focused && focusVisible.width >= 44 && focusVisible.outline !== 'none', JSON.stringify(focusVisible));
  const buttonHeights = await page.locator('[data-learning-kind="stepper"] button').evaluateAll((buttons) => buttons.map((button) => button.getBoundingClientRect().height));
  check('A', 'regular buttons meet 44px target', buttonHeights.every((height) => height >= 44), JSON.stringify(buttonHeights));
  await page.screenshot({ path: path.join(SITE, 'qa/wf-task6-learning-desktop.png'), fullPage: false });

  // B: actual IntersectionObserver offscreen pause.
  await play(page).click();
  await page.evaluate(() => scrollTo(0, document.body.scrollHeight));
  await page.waitForFunction(() => document.querySelector('[data-learning-kind="stepper"] [data-learning-action="play"]').textContent === '播放', null, { timeout: 2000 });
  const offscreenState = await activeState(page);
  await page.waitForTimeout(1150);
  check('B', 'offscreen playback pauses without hidden advancement', await activeState(page) === offscreenState && (await play(page).textContent()) === '播放');
  await context.close();

  // C: reduced motion disables autoplay but retains manual states and all text.
  const reduced = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
  const reducedPage = await reduced.newPage();
  observe(reducedPage);
  await reducedPage.goto(url, { waitUntil: 'load' });
  check('C', 'reduced-motion disables play', await play(reducedPage).isDisabled());
  await reducedPage.locator('[data-learning-kind="stepper"] [data-learning-action="next"]').click();
  check('C', 'reduced-motion keeps manual state switching', await activeState(reducedPage) === 'end');
  await reducedPage.locator('.fig-learning-equivalent > summary').first().click();
  check('C', 'reduced-motion retains every textual state', await reducedPage.locator('[data-learning-kind="stepper"] [data-text-state]').count() === 2);
  await reduced.close();

  // D: 390px responsive selection, font floor, and legacy compatibility.
  const mobile = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'no-preference' });
  const mobilePage = await mobile.newPage();
  observe(mobilePage);
  await mobilePage.goto(url, { waitUntil: 'load' });
  const layout = await mobilePage.evaluate(() => {
    const figure = document.querySelector('[data-learning-kind="stepper"]');
    const body = figure.querySelector('.fig-body');
    const visibleSvg = figure.querySelector('[data-layout="mobile"] .fig-svg');
    const text = [...visibleSvg.querySelectorAll('text')];
    const scale = visibleSvg.getBoundingClientRect().width / visibleSvg.viewBox.baseVal.width;
    const legacy = document.querySelector('[data-fig="fixture#legacy"]');
    const ids = [...document.querySelectorAll('[id]')].map((element) => element.id);
    return {
      mobileVisible: visibleSvg.checkVisibility(),
      desktopHidden: !figure.querySelector('[data-layout="desktop"]').checkVisibility(),
      figureOverflow: body.scrollWidth - body.clientWidth,
      documentOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      minEffectiveFont: Math.min(...text.map((node) => parseFloat(getComputedStyle(node).fontSize) * scale)),
      compressedText: figure.querySelectorAll('textLength,lengthAdjust').length + figure.querySelectorAll('[textLength],[lengthAdjust]').length,
      legacyMinWidth: getComputedStyle(legacy.querySelector('.fig-svg')).minWidth,
      legacyScrollable: legacy.querySelector('.fig-body').scrollWidth > legacy.querySelector('.fig-body').clientWidth,
      duplicateIds: ids.length - new Set(ids).size,
    };
  });
  check('D', '390px selects pre-rendered mobile SVG without JS layout work', layout.mobileVisible && layout.desktopHidden, JSON.stringify(layout));
  check('D', '390px learning figure has no horizontal scroll', layout.figureOverflow <= 1 && layout.documentOverflow <= 1, JSON.stringify(layout));
  check('D', 'effective rendered font is at least 11px', layout.minEffectiveFont >= 11, `min=${layout.minEffectiveFont}`);
  check('D', 'learning text has no secondary horizontal compression', layout.compressedText === 0);
  check('D', 'legacy 640px minimum and local scrolling remain', layout.legacyMinWidth === '640px' && layout.legacyScrollable, JSON.stringify(layout));
  check('D', 'dual pre-render creates no duplicate DOM IDs', layout.duplicateIds === 0);
  await mobilePage.screenshot({ path: path.join(SITE, 'qa/wf-task6-learning-mobile-390.png'), fullPage: false });
  await mobile.close();

  // E: no-JS initial layout, details, and print equivalence.
  const nojs = await browser.newContext({ viewport: { width: 390, height: 844 }, javaScriptEnabled: false });
  const nojsPage = await nojs.newPage();
  await nojsPage.goto(url, { waitUntil: 'load' });
  const nojsState = await nojsPage.evaluate(() => {
    const figure = document.querySelector('[data-learning-kind="stepper"]');
    const details = figure.querySelector('.fig-learning-equivalent');
    details.open = true;
    return {
      active: figure.dataset.active,
      mobileVisible: figure.querySelector('[data-state="start"][data-layout="mobile"]').checkVisibility(),
      laterHidden: !figure.querySelector('[data-state="end"][data-layout="mobile"]').checkVisibility(),
      controlsHidden: !figure.querySelector('[data-learning-controls]').checkVisibility(),
      textStates: [...details.querySelectorAll('[data-text-state]')].filter((node) => node.checkVisibility()).length,
    };
  });
  check('E', 'no-JS shows initial mobile state and hides later SVG', nojsState.active === 'start' && nojsState.mobileVisible && nojsState.laterHidden, JSON.stringify(nojsState));
  check('E', 'no-JS controls stay hidden and all text remains reachable', nojsState.controlsHidden && nojsState.textStates === 2, JSON.stringify(nojsState));
  const closedScreen = await nojsPage.evaluate(() => {
    const details = document.querySelector('[data-learning-kind="stepper"] .fig-learning-equivalent');
    details.open = false;
    return {
      open: details.open,
      visibleText: [...details.querySelectorAll('[data-text-state]')].filter((node) => node.checkVisibility()).length,
    };
  });
  check('E', 'no-JS screen hides textual states after details closes', closedScreen.open === false && closedScreen.visibleText === 0, JSON.stringify(closedScreen));
  await nojsPage.emulateMedia({ media: 'print' });
  await nojsPage.waitForFunction(() => [...document.querySelectorAll('[data-learning-kind="stepper"] [data-text-state]')].filter((node) => node.checkVisibility()).length === 2, null, { timeout: 3000 });
  const printText = await nojsPage.evaluate(() => [...document.querySelectorAll('[data-learning-kind="stepper"] [data-text-state]')].filter((node) => node.checkVisibility()).length);
  check('E', 'no-JS print exposes all textual states', printText === 2, `visible=${printText}`);
  await nojsPage.emulateMedia({ media: 'screen' });
  await nojsPage.setViewportSize({ width: 1440, height: 900 });
  const nojsDesktop = await nojsPage.evaluate(() => {
    const figure = document.querySelector('[data-learning-kind="stepper"]');
    return {
      desktopVisible: figure.querySelector('[data-state="start"][data-layout="desktop"]').checkVisibility(),
      mobileHidden: !figure.querySelector('[data-state="start"][data-layout="mobile"]').checkVisibility(),
    };
  });
  check('E', 'no-JS desktop selects the desktop pre-render', nojsDesktop.desktopVisible && nojsDesktop.mobileHidden, JSON.stringify(nojsDesktop));
  await nojs.close();

  // F: independently selected dark semantic tokens.
  const dark = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: 'dark', reducedMotion: 'reduce' });
  const darkPage = await dark.newPage();
  observe(darkPage);
  await darkPage.goto(url, { waitUntil: 'load' });
  const darkInk = await darkPage.evaluate(() => getComputedStyle(document.querySelector('[data-learning-kind="stepper"]')).getPropertyValue('--fig-ink').trim());
  check('F', 'dark mode inherits independently selected figure tokens', darkInk === '#f5f5f7', darkInk);
  await darkPage.screenshot({ path: path.join(SITE, 'qa/wf-task6-learning-dark.png'), fullPage: false });
  await dark.close();
} catch (error) {
  check('Z', 'browser flow completes', false, error.stack?.split('\n').slice(0, 3).join(' | ') ?? String(error));
} finally {
  await browser.close();
  await new Promise((resolve) => server.close(resolve));
}

check('Z', 'no uncaught page errors', pageErrors.length === 0, pageErrors.join(' | '));
check('Z', 'no console errors', consoleErrors.length === 0, consoleErrors.join(' | '));
const report = { tool: 'qa-learning-figure', fixture: 'dummy-two-state', url, checks, failures, pageErrors, consoleErrors, runtimeBytes: Buffer.byteLength(runtime) };
if (outArg) {
  const out = path.resolve(process.cwd(), outArg.slice('--out='.length));
  mkdirSync(path.dirname(out), { recursive: true });
  writeFileSync(out, `${JSON.stringify(report, null, 2)}\n`);
  console.log(`[learning] output → ${out}`);
}
console.log(`[learning] checks=${checks} failures=${failures.length} runtimeBytes=${report.runtimeBytes}`);
process.exit(failures.length ? 1 : 0);
