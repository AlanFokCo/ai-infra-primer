// W-F0 Task 6: real-browser gate for a dummy two-state learning figure.
// The fixture is generated in memory; no production chapter is migrated.
import { chromium } from 'playwright';
import { build } from 'esbuild';
import { createServer } from 'node:http';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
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
