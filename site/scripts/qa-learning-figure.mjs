// W-F0 Task 6: real-browser gate for a dummy two-state learning figure.
// The fixture is generated in memory; no production chapter is migrated.
import { chromium } from 'playwright';
import { build } from 'esbuild';
import { createServer } from 'node:http';
import { readFileSync, mkdirSync, writeFileSync, existsSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { emitLearningFigure } from './lib/learning-figure.mjs';
import { renderRegisteredFigure } from './lib/figure-routing.mjs';
import { computeFaTileBudgetState } from './lib/figures/learning/fa-tile-budget.mjs';
import { computeFa3Phase } from './lib/figures/learning/fa3-pingpong.mjs';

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

// ---- W-F1 real-route gates for the two learning-figure pilots ----
// Serves the built site (site/dist) under its GitHub-Pages base and exercises the
// upgraded learning figure on its actual chapter route. Registered pilots:
//   - inference 4.1 continuous batching (stepper, mini-only);
//   - gpu 6.3 FlashAttention tile budget (parameters, four discrete presets).
// The dummy fixture flow below remains the default when --route is absent.
const routeArg = args.find((arg) => arg.startsWith('--route='));

const PILOT_ROUTES = {
  '/ai-infra-primer/inference/04-scheduling-and-batching/01-continuous-batching/': {
    kind: 'stepper',
    initial: 'iter-3',
    states: ['iter-0', 'iter-1', 'iter-2', 'iter-3', 'iter-4', 'iter-5', 'iter-6', 'iter-7', 'iter-8'],
    shotPrefix: 'wf1-pilot',
  },
  '/ai-infra-primer/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/': {
    kind: 'parameters',
    initial: 'tm128-tn64',
    states: ['tm64-tn64', 'tm128-tn64', 'tm192-tn64', 'tm128-tn128'],
    shotPrefix: 'wf1-gpu-pilot',
    caveatCount: 22,
    // Task 3: the same route now also carries the FA3 phase stepper (second learning
    // figure). Its checks run in the dedicated block below; the parameters flow above
    // is unchanged except the legacy figure census (4 static → 3 static + 2 learning).
    stepper: {
      initial: 'wg1-softmax',
      states: ['serial', 'wg1-softmax', 'wg2-softmax', 'next-tile', 'summary'],
      shotPrefix: 'wf1-gpu-fa3',
    },
  },
};

async function runRouteChecks(route) {
  const BASE = '/ai-infra-primer';
  const dist = path.join(SITE, 'dist');
  const config = PILOT_ROUTES[route];
  if (!config) {
    console.error(`[learning] unregistered pilot route ${route}; registered: ${Object.keys(PILOT_ROUTES).join(' , ')}`);
    process.exit(2);
  }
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
  // Fresh-evidence guard: figures are baked into generated Markdown by build:content,
  // so a built page older than its generated chapter is stale (astro build alone is not enough).
  const generated = path.join(SITE, 'src/generated/chapters', `${rel.replace(/^\/|\/$/g, '')}.md`);
  if (existsSync(generated) && statSync(generated).mtimeMs > statSync(entry).mtimeMs) {
    console.error('[learning] NOT VERIFIED: STALE DIST — generated chapter is newer than the built page; run `npm --prefix site run build:content && npm --prefix site run build` first.');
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
  const isStepper = config.kind === 'stepper';
  const FIG = `.fig-learning[data-learning-kind="${config.kind}"]`;
  const active = (page) => page.locator(FIG).getAttribute('data-active');
  const playBtn = (page) => page.locator(`${FIG} [data-learning-action="play"]`);
  const range = (page) => page.locator(`${FIG} input[type="range"]`);
  const click = (page, action) => page.locator(`${FIG} [data-learning-action="${action}"]`).click();
  const STATES = config.states;
  const INITIAL = config.initial;
  const LAST = STATES[STATES.length - 1];
  const FIRST = STATES[0];
  const shot = (name) => path.join(SITE, `qa/${config.shotPrefix}-${name}.png`);
  const panelText = (page, state, layout = 'desktop') => page.locator(`${FIG} [data-state="${state}"][data-layout="${layout}"]`).textContent();

  mkdirSync(path.join(SITE, 'qa'), { recursive: true });
  try {
    // A: desktop default, controls, keyboard, boundaries, playback, no aggregate leakage.
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'no-preference' });
    const page = await context.newPage();
    observe(page);
    await page.goto(url, { waitUntil: 'load' });
    await page.waitForTimeout(600);
    check('A', isStepper ? 'exactly one learning stepper on the pilot route' : 'exactly one learning parameters figure on the pilot route',
      await page.locator(FIG).count() === 1);
    check('A', 'controls opt in only with JS', await page.locator(`${FIG} [data-learning-controls]`).isVisible());
    check('A', `${STATES.length} states × 2 layouts pre-rendered`, await page.locator(`${FIG} .fig-learning-state`).count() === STATES.length * 2);
    check('A', 'initial desktop panel visible, later hidden',
      await page.locator(`${FIG} [data-state="${INITIAL}"][data-layout="desktop"]`).isVisible()
      && !(await page.locator(`${FIG} [data-state="${LAST}"][data-layout="desktop"]`).isVisible()));
    const heading = await page.locator(FIG).evaluate((figure) => {
      const tag = figure.querySelector('.fig-tag').getBoundingClientRect();
      const question = figure.querySelector('.fig-learning-question').getBoundingClientRect();
      return { tagBottom: tag.bottom, questionTop: question.top };
    });
    check('A', 'figure tag and question do not overlap', heading.tagBottom <= heading.questionTop, JSON.stringify(heading));

    if (isStepper) {
      check('A', 'default is iteration 3 with no autoplay', await active(page) === 'iter-3' && (await playBtn(page).textContent()) === '播放');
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
      await page.screenshot({ path: shot('desktop'), fullPage: false });

      // B: offscreen playback pauses.
      await click(page, 'reset');
      await playBtn(page).click();
      await page.evaluate(() => scrollTo(0, document.body.scrollHeight));
      await page.waitForFunction((sel) => document.querySelector(`${sel} [data-learning-action="play"]`).textContent === '播放', FIG, { timeout: 2500 });
      const offscreen = await active(page);
      await page.waitForTimeout(1150);
      check('B', 'offscreen playback pauses without hidden advancement', await active(page) === offscreen && (await playBtn(page).textContent()) === '播放');
    } else {
      // Parameters pilot (gpu 6.3 tile budget): discrete presets only, native range + reset.
      check('A', 'default is the book preset tm128-tn64', await active(page) === INITIAL);
      const TILE_ANCHOR = '06-low-precision-attention-kernels/03-flashattention-kernel#sig-tile 预算：shared 松（64/227 KB）/ register 紧（252/255）→ T_M=128';
      check('A', 'legacy full data-fig anchor is byte-exact', await page.locator(FIG).getAttribute('data-fig') === TILE_ANCHOR, await page.locator(FIG).getAttribute('data-fig'));
      const defaultText = await panelText(page, INITIAL);
      check('A', 'default 128×64 shows 64 KiB / 252 / 余 3',
        defaultText.includes('64 KiB') && defaultText.includes('252') && defaultText.includes('余 3'), defaultText.slice(0, 120));
      check('A', 'R_aux=28 visible in the default SVG with disclosures closed', defaultText.includes('R_aux=28'));
      const isNeutralTag = (text) => /shared/.test(text) && /register/.test(text)
        && !/64\/227|252\/255|T_M=128|64 KiB|252/.test(text);
      const defaultTag = await page.locator(`${FIG} .fig-tag`).textContent();
      check('A', 'tile fig-tag is state-neutral (no default-only numbers)', isNeutralTag(defaultTag), defaultTag);
      const defaultLive = await page.locator(`${FIG} [data-learning-summary]`).textContent();
      check('A', 'default live summary carries its state label exactly once',
        defaultLive.startsWith(`${await page.locator(`${FIG} output`).textContent()}：`) && defaultLive.split('T_M=128 · T_N=64（书默认）').length - 1 === 1, defaultLive.slice(0, 90));
      check('A', 'no stepper transport buttons (parameters uses range + reset)',
        await page.locator(`${FIG} [data-learning-action="play"], ${FIG} [data-learning-action="previous"], ${FIG} [data-learning-action="next"]`).count() === 0);
      check('A', 'reset control is labelled 回到默认', (await page.locator(`${FIG} [data-learning-action="reset"]`).textContent()).trim() === '回到默认');
      const desktopFont = await page.locator(FIG).evaluate((figure) => {
        const svg = figure.querySelector(`[data-state="${figure.dataset.active}"][data-layout="desktop"] .fig-svg`);
        const scale = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
        return Math.min(...[...svg.querySelectorAll('text')].map((node) => parseFloat(getComputedStyle(node).fontSize) * scale));
      });
      check('A', 'desktop effective rendered font is at least 11px', desktopFont >= 11, `min=${desktopFont}`);
      // Serialized spec and textual equivalents must equal a fresh shared-compute call.
      const specAgreement = await page.locator(FIG).evaluate((figure) => {
        const spec = JSON.parse(figure.querySelector('script[data-learning-spec]').textContent);
        const rows = {};
        for (const section of figure.querySelectorAll('[data-text-state]')) {
          rows[section.dataset.textState] = [...section.querySelectorAll('tr')].map((tr) => [...tr.querySelectorAll('td')].map((td) => td.textContent));
        }
        return { spec, rows };
      });
      let specOk = specAgreement.spec.initial === INITIAL && specAgreement.spec.states.length === STATES.length;
      let textOk = true;
      for (const stateId of STATES) {
        const fresh = computeFaTileBudgetState(stateId);
        const entry = specAgreement.spec.states.find((s) => s.id === stateId);
        if (!entry || JSON.stringify(entry.data) !== JSON.stringify(fresh)) specOk = false;
        if (JSON.stringify(specAgreement.rows[stateId]) !== JSON.stringify(fresh.values)) textOk = false;
      }
      check('A', 'serialized spec equals fresh shared compute for all 4 presets', specOk);
      check('A', 'textual equivalent tables equal fresh shared compute for all 4 presets', textOk);
      const caveats = await page.evaluate(() => {
        const els = [...document.querySelectorAll('[data-caveat-id]')];
        return { count: els.length, visible: els.every((el) => el.checkVisibility()), inDetails: els.filter((el) => el.closest('details')).length };
      });
      check('A', '22 correctness premises visible on the route, none in disclosures',
        caveats.count === config.caveatCount && caveats.visible && caveats.inDetails === 0, JSON.stringify(caveats));
      // Keyboard on the native range: Home/End/arrows select discrete presets.
      await range(page).focus();
      await page.keyboard.press('End');
      check('A', 'End selects tm128-tn128', await active(page) === LAST);
      const wideText = await panelText(page, LAST);
      check('A', '128×128 shows 96 KiB / 348 / 超限 93 / 不可行',
        wideText.includes('96 KiB') && wideText.includes('348') && wideText.includes('超限 93') && wideText.includes('不可行'));
      await page.keyboard.press('Home');
      check('A', 'Home selects tm64-tn64', await active(page) === FIRST);
      const smallText = await panelText(page, FIRST);
      check('A', '64×64 shows 48 KiB / 140 / 余 115 / 可行',
        smallText.includes('48 KiB') && smallText.includes('140') && smallText.includes('余 115') && smallText.includes('可行'));
      await page.keyboard.press('ArrowRight');
      check('A', 'ArrowRight selects tm128-tn64', await active(page) === 'tm128-tn64');
      await page.keyboard.press('ArrowLeft');
      check('A', 'ArrowLeft selects tm64-tn64', await active(page) === FIRST);
      await range(page).fill('2');
      check('A', 'range selects tm192-tn64', await active(page) === 'tm192-tn64');
      const tallText = await panelText(page, 'tm192-tn64');
      check('A', '192×64 shows 80 KiB / 364 / 超限 109 / 不可行',
        tallText.includes('80 KiB') && tallText.includes('364') && tallText.includes('超限 109') && tallText.includes('不可行'));
      const tallTag = await page.locator(`${FIG} .fig-tag`).textContent();
      check('A', 'non-default 192×64 tag no longer claims T_M=128 / 64 KiB / 252', isNeutralTag(tallTag), tallTag);
      // The emitter namespaces ids to hex tokens, so match the pattern element and any
      // url(#…)-filled rect (the hatch is the only url fill in this figure).
      const hatch = await page.locator(`${FIG} [data-state="tm192-tn64"][data-layout="desktop"] pattern`).count();
      const hatchUse = await page.locator(`${FIG} [data-state="tm192-tn64"][data-layout="desktop"] rect[fill^="url(#"]`).count();
      check('A', 'over-limit segment uses hatch secondary encoding (not color alone)', hatch >= 1 && hatchUse >= 1, `pattern=${hatch} urlFill=${hatchUse}`);
      const liveSummary = await page.locator(`${FIG} [data-learning-summary]`).textContent();
      check('A', 'aria-live summary updates with the selected preset', liveSummary.includes('364') && liveSummary.includes('不可行'), liveSummary.slice(0, 80));
      check('A', 'live summary repeats the selected state label once, not twice', liveSummary.split('T_M=192 · T_N=64').length - 1 === 1, liveSummary.slice(0, 90));
      await click(page, 'reset');
      check('A', 'reset restores the book default tm128-tn64', await active(page) === INITIAL);
      const resetTag = await page.locator(`${FIG} .fig-tag`).textContent();
      const resetLive = await page.locator(`${FIG} [data-learning-summary]`).textContent();
      check('A', 'reset restores default panel/summary and keeps the neutral tag',
        isNeutralTag(resetTag) && resetLive.includes('64 KiB') && resetLive.split('T_M=128 · T_N=64（书默认）').length - 1 === 1, `${resetTag} | ${resetLive.slice(0, 80)}`);
      // Legacy support/reference figures on the same route keep their static path.
      const legacy = await page.evaluate(() => ({
        sig: document.querySelectorAll('figure.fig-sig').length,
        reference: document.querySelectorAll('details.fig-reference figure.fig').length,
        learning: document.querySelectorAll('figure.fig-learning').length,
      }));
      const expectLearning = config.stepper ? 2 : 1;
      const expectSig = config.stepper ? 3 : 4;
      check('A', `legacy figures intact: ${expectSig} static + 1 reference disclosure + ${expectLearning} learning`,
        legacy.sig === expectSig && legacy.reference === 1 && legacy.learning === expectLearning, JSON.stringify(legacy));
      // Per-state desktop evidence (all four presets, real route). Center the figure
      // and shoot the SVG body so the sticky site header cannot cover the panel titles.
      for (let i = 0; i < STATES.length; i += 1) {
        await range(page).fill(String(i));
        await page.waitForTimeout(120);
        await page.locator(FIG).evaluate((el) => el.scrollIntoView({ block: 'center' }));
        await page.locator(`${FIG} .fig-body`).screenshot({ path: shot(`desktop-${STATES[i]}`) });
      }
      await click(page, 'reset');
      await page.screenshot({ path: shot('desktop'), fullPage: false });
    }
    await context.close();

    // C: reduced motion disables play (stepper) but keeps manual states and all text.
    const reduced = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
    const reducedPage = await reduced.newPage();
    observe(reducedPage);
    await reducedPage.goto(url, { waitUntil: 'load' });
    if (isStepper) {
      check('C', 'reduced-motion disables play', await playBtn(reducedPage).isDisabled());
      await click(reducedPage, 'next');
      check('C', 'reduced-motion keeps manual switching', await active(reducedPage) === 'iter-4');
    } else {
      check('C', 'reduced-motion parameters figure has no play control', await reducedPage.locator(`${FIG} [data-learning-action="play"]`).count() === 0);
      await range(reducedPage).focus();
      await reducedPage.keyboard.press('ArrowRight');
      check('C', 'reduced-motion keeps manual preset switching', await active(reducedPage) === 'tm192-tn64');
      await click(reducedPage, 'reset');
      check('C', 'reduced-motion reset restores the book default', await active(reducedPage) === INITIAL);
      check('C', 'reduced-motion learning SVG has no SMIL', await reducedPage.locator(`${FIG} animate, ${FIG} animateMotion, ${FIG} animateTransform, ${FIG} set`).count() === 0);
    }
    await reducedPage.locator(`${FIG} .fig-learning-equivalent > summary`).click();
    check('C', `reduced-motion retains all ${STATES.length} textual states`, await reducedPage.locator(`${FIG} [data-text-state]`).count() === STATES.length);
    await reduced.close();

    // D: 390px mobile pre-render, font floor, overflow, duplicate IDs.
    const mobile = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'no-preference' });
    const mobilePage = await mobile.newPage();
    observe(mobilePage);
    await mobilePage.goto(url, { waitUntil: 'load' });
    const layout = await mobilePage.evaluate(({ sel, initial }) => {
      const figure = document.querySelector(sel);
      const body = figure.querySelector('.fig-body');
      const visibleSvg = figure.querySelector(`[data-state="${initial}"][data-layout="mobile"] .fig-svg`);
      const text = [...visibleSvg.querySelectorAll('text')];
      const scale = visibleSvg.getBoundingClientRect().width / visibleSvg.viewBox.baseVal.width;
      const ids = [...document.querySelectorAll('[id]')].map((element) => element.id);
      const legacySvg = document.querySelector('figure.fig-sig .fig-svg');
      return {
        mobileVisible: visibleSvg.checkVisibility(),
        desktopHidden: !figure.querySelector(`[data-state="${initial}"][data-layout="desktop"]`).checkVisibility(),
        figureOverflow: body.scrollWidth - body.clientWidth,
        documentOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        minEffectiveFont: Math.min(...text.map((node) => parseFloat(getComputedStyle(node).fontSize) * scale)),
        compressedText: figure.querySelectorAll('[textLength],[lengthAdjust]').length,
        duplicateIds: ids.length - new Set(ids).size,
        legacyMinWidth: legacySvg ? getComputedStyle(legacySvg).minWidth : null,
        legacyScrollable: legacySvg ? legacySvg.closest('.fig-body').scrollWidth > legacySvg.closest('.fig-body').clientWidth : null,
      };
    }, { sel: FIG, initial: INITIAL });
    check('D', '390px selects pre-rendered mobile SVG', layout.mobileVisible && layout.desktopHidden, JSON.stringify(layout));
    check('D', '390px learning figure has no horizontal scroll', layout.figureOverflow <= 1 && layout.documentOverflow <= 1, JSON.stringify(layout));
    check('D', 'effective rendered font is at least 11px', layout.minEffectiveFont >= 11, `min=${layout.minEffectiveFont}`);
    check('D', 'no secondary horizontal compression', layout.compressedText === 0);
    check('D', 'dual pre-render creates no duplicate DOM IDs', layout.duplicateIds === 0);
    if (!isStepper) {
      check('D', 'legacy 640px minimum and local scrolling remain on the pilot route',
        layout.legacyMinWidth === '640px' && layout.legacyScrollable, JSON.stringify({ minWidth: layout.legacyMinWidth, scrollable: layout.legacyScrollable }));
      const mobileDefaultText = await panelText(mobilePage, INITIAL, 'mobile');
      check('D', '390px default mobile panel shows 64 KiB / 252 / 余 3 / R_aux=28',
        mobileDefaultText.includes('64 KiB') && mobileDefaultText.includes('252') && mobileDefaultText.includes('余 3') && mobileDefaultText.includes('R_aux=28'));
      // Per-state mobile evidence (all four presets, real 390px route), SVG body centered.
      for (let i = 0; i < STATES.length; i += 1) {
        await range(mobilePage).fill(String(i));
        await mobilePage.waitForTimeout(120);
        await mobilePage.locator(FIG).evaluate((el) => el.scrollIntoView({ block: 'center' }));
        await mobilePage.locator(`${FIG} .fig-body`).screenshot({ path: shot(`mobile-${STATES[i]}`) });
      }
      await click(mobilePage, 'reset');
    }
    await mobilePage.screenshot({ path: shot('mobile-390'), fullPage: false });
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
    const printClosed = await nojsPage.evaluate(({ sel, initial }) => {
      const details = document.querySelector(`${sel} .fig-learning-equivalent`);
      return {
        open: details.open,
        visibleText: [...details.querySelectorAll('[data-text-state]')].filter((node) => node.checkVisibility()).length,
        activeSvgVisible: document.querySelector(`${sel} [data-state="${initial}"][data-layout="mobile"]`).checkVisibility(),
      };
    }, { sel: FIG, initial: INITIAL });
    check('E', `real-route print from closed details exposes all ${STATES.length} textual states`, printClosed.open === false && printClosed.visibleText === STATES.length && printClosed.activeSvgVisible, JSON.stringify(printClosed));
    await nojsPage.emulateMedia({ media: 'screen' });
    const nojsState = await nojsPage.evaluate(({ sel, initial, last }) => {
      const figure = document.querySelector(sel);
      const details = figure.querySelector('.fig-learning-equivalent');
      details.open = true;
      return {
        active: figure.dataset.active,
        mobileVisible: figure.querySelector(`[data-state="${initial}"][data-layout="mobile"]`).checkVisibility(),
        laterHidden: !figure.querySelector(`[data-state="${last}"][data-layout="mobile"]`).checkVisibility(),
        controlsHidden: !figure.querySelector('[data-learning-controls]').checkVisibility(),
        textStates: [...details.querySelectorAll('[data-text-state]')].filter((node) => node.checkVisibility()).length,
      };
    }, { sel: FIG, initial: INITIAL, last: LAST });
    check('E', `no-JS shows initial mobile ${INITIAL} and hides later SVG`, nojsState.active === INITIAL && nojsState.mobileVisible && nojsState.laterHidden, JSON.stringify(nojsState));
    check('E', `no-JS controls hidden and all ${STATES.length} text states reachable`, nojsState.controlsHidden && nojsState.textStates === STATES.length, JSON.stringify(nojsState));
    await nojsPage.emulateMedia({ media: 'print' });
    await nojsPage.waitForFunction(({ sel, count }) => [...document.querySelectorAll(`${sel} [data-text-state]`)].filter((node) => node.checkVisibility()).length === count, { sel: FIG, count: STATES.length }, { timeout: 3000 });
    const openedPrint = await nojsPage.evaluate((sel) => {
      const details = document.querySelector(`${sel} .fig-learning-equivalent`);
      return { open: details.open, visibleText: [...details.querySelectorAll('[data-text-state]')].filter((node) => node.checkVisibility()).length };
    }, FIG);
    check('E', `no-JS print exposes all ${STATES.length} textual states (details opened)`, openedPrint.open === true && openedPrint.visibleText === STATES.length, JSON.stringify(openedPrint));
    await nojsPage.emulateMedia({ media: 'screen' });
    await nojsPage.setViewportSize({ width: 1440, height: 900 });
    const nojsDesktop = await nojsPage.evaluate(({ sel, initial }) => {
      const figure = document.querySelector(sel);
      return {
        desktopVisible: figure.querySelector(`[data-state="${initial}"][data-layout="desktop"]`).checkVisibility(),
        mobileHidden: !figure.querySelector(`[data-state="${initial}"][data-layout="mobile"]`).checkVisibility(),
      };
    }, { sel: FIG, initial: INITIAL });
    check('E', 'no-JS desktop selects the desktop pre-render', nojsDesktop.desktopVisible && nojsDesktop.mobileHidden, JSON.stringify(nojsDesktop));
    await nojs.close();

    // F: dark semantic tokens.
    const dark = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: 'dark', reducedMotion: 'reduce' });
    const darkPage = await dark.newPage();
    observe(darkPage);
    await darkPage.goto(url, { waitUntil: 'load' });
    const darkInk = await darkPage.evaluate((sel) => getComputedStyle(document.querySelector(sel)).getPropertyValue('--fig-ink').trim(), FIG);
    check('F', 'dark mode inherits independently selected figure tokens', darkInk === '#f5f5f7', darkInk);
    if (!isStepper) {
      await darkPage.locator(FIG).evaluate((el) => el.scrollIntoView({ block: 'center' }));
      await darkPage.locator(`${FIG} .fig-body`).screenshot({ path: shot('dark-default') });
      await range(darkPage).fill('2');
      await darkPage.waitForTimeout(120);
      await darkPage.locator(`${FIG} .fig-body`).screenshot({ path: shot('dark-tm192-tn64') });
    }
    await dark.close();

    // G: intermediate desktop widths. Above the 40rem mobile breakpoint the 720 viewBox
    // is squeezed by the prose rail (641–~697px); the figure-scoped 14px desktop floor
    // must keep effective text ≥11px there without introducing horizontal overflow.
    if (!isStepper) {
      for (const width of [641, 660, 667, 680, 700, 720]) {
        const mid = await browser.newContext({ viewport: { width, height: 900 }, reducedMotion: 'no-preference' });
        const midPage = await mid.newPage();
        observe(midPage);
        await midPage.goto(url, { waitUntil: 'load' });
        const m = await midPage.evaluate((sel) => {
          const figure = document.querySelector(sel);
          const svg = figure.querySelector(`[data-state="${figure.dataset.active}"][data-layout="desktop"] .fig-svg`);
          const scale = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
          const body = figure.querySelector('.fig-body');
          return {
            desktopVisible: svg.checkVisibility(),
            minFont: Math.min(...[...svg.querySelectorAll('text')].map((n) => parseFloat(getComputedStyle(n).fontSize) * scale)),
            figureOverflow: body.scrollWidth - body.clientWidth,
            documentOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          };
        }, FIG);
        check('G', `${width}px desktop effective font is at least 11px`, m.desktopVisible && m.minFont >= 11, `min=${m.minFont}`);
        check('G', `${width}px has no horizontal overflow`, m.figureOverflow <= 1 && m.documentOverflow <= 1, JSON.stringify(m));
        if (width === 667) {
          await midPage.locator(FIG).evaluate((el) => el.scrollIntoView({ block: 'center' }));
          await midPage.locator(`${FIG} .fig-body`).screenshot({ path: shot('desktop-667') });
        }
        await mid.close();
      }
    }

    // H–M: FA3 phase stepper (Task 3, second learning figure on the GPU route).
    if (config.stepper) {
      const SC = config.stepper;
      const SFIG = '.fig-learning[data-learning-kind="stepper"]';
      const SSTATES = SC.states;
      const SINIT = SC.initial;
      const SFIRST = SSTATES[0];
      const SLAST = SSTATES[SSTATES.length - 1];
      const sActive = (page) => page.locator(SFIG).getAttribute('data-active');
      const sPlay = (page) => page.locator(`${SFIG} [data-learning-action="play"]`);
      const sRange = (page) => page.locator(`${SFIG} input[type="range"]`);
      const sClick = (page, action) => page.locator(`${SFIG} [data-learning-action="${action}"]`).click();
      const sShot = (name) => path.join(SITE, `qa/${SC.shotPrefix}-${name}.png`);
      const sPanelText = (page, state, layout = 'desktop') => page.locator(`${SFIG} [data-state="${state}"][data-layout="${layout}"]`).textContent();

      // H: desktop default, controls, keyboard, boundaries, playback, spec/text agreement.
      const sctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'no-preference' });
      const spage = await sctx.newPage();
      observe(spage);
      await spage.goto(url, { waitUntil: 'load' });
      await spage.waitForTimeout(600);
      check('H', 'exactly one FA3 learning stepper on the route', await spage.locator(SFIG).count() === 1);
      const FA3_ANCHOR = '06-low-precision-attention-kernels/03-flashattention-kernel#sig-FA3 pingpong：WG 间 TC/SFU 相位交错 —— 串行天花板 66.7% < 74.8%';
      check('H', 'FA3 legacy full data-fig anchor is byte-exact', await spage.locator(SFIG).getAttribute('data-fig') === FA3_ANCHOR, await spage.locator(SFIG).getAttribute('data-fig'));
      check('H', 'FA3 visible tag uses the qualified comparison',
        (await spage.locator(`${SFIG} .fig-tag`).textContent()) === 'FA3 pingpong：WG 间 TC/SFU 相位交错 —— 本教学设定串行上限 66.7% < 外部报告 74.8%', await spage.locator(`${SFIG} .fig-tag`).textContent());
      check('H', 'no duplicate FA3 figure (one stepper + one parameters)',
        await spage.locator('.fig-learning').count() === 2
        && await spage.locator('.fig-learning[data-learning-kind="parameters"]').count() === 1);
      check('H', 'stepper controls opt in only with JS', await spage.locator(`${SFIG} [data-learning-controls]`).isVisible());
      check('H', '5 states × 2 layouts pre-rendered', await spage.locator(`${SFIG} .fig-learning-state`).count() === SSTATES.length * 2);
      check('H', 'initial desktop wg1-softmax visible, summary hidden',
        await spage.locator(`${SFIG} [data-state="${SINIT}"][data-layout="desktop"]`).isVisible()
        && !(await spage.locator(`${SFIG} [data-state="${SLAST}"][data-layout="desktop"]`).isVisible()));
      check('H', 'default is wg1-softmax with no autoplay', await sActive(spage) === SINIT && (await sPlay(spage).textContent()) === '播放');
      const fa3Live = await spage.locator(`${SFIG} [data-learning-summary]`).textContent();
      check('H', 'FA3 live summary carries its state label exactly once',
        fa3Live.split('pingpong 相位 A：WG1 做 softmax').length - 1 === 1, fa3Live.slice(0, 100));
      await sClick(spage, 'next');
      check('H', 'next advances to wg2-softmax', await sActive(spage) === 'wg2-softmax');
      await sClick(spage, 'previous');
      check('H', 'previous returns to wg1-softmax', await sActive(spage) === SINIT);
      await sClick(spage, 'reset');
      check('H', 'reset restores wg1-softmax default', await sActive(spage) === SINIT);
      await sRange(spage).focus();
      await spage.keyboard.press('End');
      check('H', 'End selects summary', await sActive(spage) === SLAST);
      check('H', 'summary next disabled (upper boundary)', await spage.locator(`${SFIG} [data-learning-action="next"]`).isDisabled());
      await spage.keyboard.press('Home');
      check('H', 'Home selects serial', await sActive(spage) === SFIRST);
      check('H', 'serial previous disabled (lower boundary)', await spage.locator(`${SFIG} [data-learning-action="previous"]`).isDisabled());
      await spage.keyboard.press('ArrowRight');
      check('H', 'ArrowRight selects wg1-softmax', await sActive(spage) === SINIT);
      await spage.keyboard.press('ArrowLeft');
      check('H', 'ArrowLeft selects serial', await sActive(spage) === SFIRST);
      await sClick(spage, 'reset');
      await sPlay(spage).click();
      await spage.waitForTimeout(100);
      await sPlay(spage).click();
      const sPaused = await sActive(spage);
      await spage.waitForTimeout(1150);
      check('H', 'play then pause stops advancement', sPaused === SINIT && await sActive(spage) === SINIT && (await sPlay(spage).textContent()) === '播放');
      await sPlay(spage).click();
      await spage.waitForFunction((sel) => document.querySelector(sel).dataset.active === 'summary', SFIG, { timeout: 8000 });
      await spage.waitForFunction((sel) => document.querySelector(`${sel} [data-learning-action="play"]`).textContent === '播放', SFIG, { timeout: 3000 });
      check('H', 'play advances and stops at summary', await sActive(spage) === SLAST);
      // Serialized spec + textual equivalents must equal a fresh shared-compute call.
      const sAgreement = await spage.locator(SFIG).evaluate((figure) => {
        const spec = JSON.parse(figure.querySelector('script[data-learning-spec]').textContent);
        const rows = {};
        for (const section of figure.querySelectorAll('[data-text-state]')) {
          rows[section.dataset.textState] = [...section.querySelectorAll('tr')].map((tr) => [...tr.querySelectorAll('td')].map((td) => td.textContent));
        }
        return { spec, rows };
      });
      let sSpecOk = sAgreement.spec.kind === 'stepper' && sAgreement.spec.initial === SINIT && sAgreement.spec.states.length === SSTATES.length;
      let sTextOk = true;
      let sPhaseOk = true;
      for (const stateId of SSTATES) {
        const fresh = computeFa3Phase(stateId);
        const entry = sAgreement.spec.states.find((s) => s.id === stateId);
        if (!entry || JSON.stringify(entry.data) !== JSON.stringify(fresh)) sSpecOk = false;
        if (JSON.stringify(sAgreement.rows[stateId]) !== JSON.stringify(fresh.values)) sTextOk = false;
        // Complementarity from the serialized lanes: never both MMA WGs on one TC lane;
        // pingpong states fully complementary (one SFU + one TC per column).
        const lanes = entry?.data?.lanes ?? [];
        const mma = lanes.filter((l) => l.role === 'mma');
        const cols = mma[0]?.cells.length ?? 0;
        for (let c = 0; c < cols; c += 1) {
          const units = mma.map((l) => l.cells[c].unit);
          if (units.filter((u) => u === 'tc').length > 1) sPhaseOk = false;
          if (stateId !== 'serial' && [...units].sort().join(',') !== 'sfu,tc') sPhaseOk = false;
        }
      }
      check('H', 'serialized spec equals fresh shared compute for all 5 states', sSpecOk);
      check('H', 'textual equivalent tables equal fresh shared compute for all 5 states', sTextOk);
      check('H', 'serialized lanes keep complementary TC/SFU phases (no shared TC lane)', sPhaseOk);
      const sFigText = await spage.locator(SFIG).textContent();
      check('H', 'IntraWGOverlap vs UseSchedulerBarrier distinction preserved', sFigText.includes('IntraWGOverlap') && sFigText.includes('UseSchedulerBarrier'));
      check('H', 'no SMIL in the stepper', await spage.locator(`${SFIG} animate, ${SFIG} animateMotion, ${SFIG} animateTransform, ${SFIG} set`).count() === 0);
      const sDesktopFont = await spage.locator(SFIG).evaluate((figure) => {
        const svg = figure.querySelector(`[data-state="${figure.dataset.active}"][data-layout="desktop"] .fig-svg`);
        const scale = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
        return Math.min(...[...svg.querySelectorAll('text')].map((n) => parseFloat(getComputedStyle(n).fontSize) * scale));
      });
      check('H', 'desktop effective rendered font is at least 11px', sDesktopFont >= 11, `min=${sDesktopFont}`);
      // Per-state desktop evidence (all five states, real route).
      for (let i = 0; i < SSTATES.length; i += 1) {
        await sRange(spage).fill(String(i));
        await spage.waitForTimeout(120);
        await spage.locator(SFIG).evaluate((el) => el.scrollIntoView({ block: 'center' }));
        await spage.locator(`${SFIG} .fig-body`).screenshot({ path: sShot(`desktop-${SSTATES[i]}`) });
      }
      await sClick(spage, 'reset');
      // Offscreen playback pauses.
      await sPlay(spage).click();
      await spage.evaluate(() => scrollTo(0, document.body.scrollHeight));
      await spage.waitForFunction((sel) => document.querySelector(`${sel} [data-learning-action="play"]`).textContent === '播放', SFIG, { timeout: 2500 });
      const sOffscreen = await sActive(spage);
      await spage.waitForTimeout(1150);
      check('H', 'offscreen playback pauses without hidden advancement', await sActive(spage) === sOffscreen && (await sPlay(spage).textContent()) === '播放');
      await spage.screenshot({ path: sShot('desktop'), fullPage: false });
      await sctx.close();

      // I: reduced motion disables play but keeps manual states and all text.
      const sReduced = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
      const sReducedPage = await sReduced.newPage();
      observe(sReducedPage);
      await sReducedPage.goto(url, { waitUntil: 'load' });
      check('I', 'reduced-motion disables play', await sPlay(sReducedPage).isDisabled());
      await sClick(sReducedPage, 'next');
      check('I', 'reduced-motion keeps manual switching', await sActive(sReducedPage) === 'wg2-softmax');
      await sReducedPage.locator(`${SFIG} .fig-learning-equivalent > summary`).click();
      check('I', 'reduced-motion retains all 5 textual states', await sReducedPage.locator(`${SFIG} [data-text-state]`).count() === SSTATES.length);
      await sReduced.close();

      // J: 390px mobile pre-render, font floor, overflow, duplicate IDs.
      const sMobile = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'no-preference' });
      const sMobilePage = await sMobile.newPage();
      observe(sMobilePage);
      await sMobilePage.goto(url, { waitUntil: 'load' });
      const sLayout = await sMobilePage.evaluate(({ sel, initial }) => {
        const figure = document.querySelector(sel);
        const body = figure.querySelector('.fig-body');
        const visibleSvg = figure.querySelector(`[data-state="${initial}"][data-layout="mobile"] .fig-svg`);
        const text = [...visibleSvg.querySelectorAll('text')];
        const scale = visibleSvg.getBoundingClientRect().width / visibleSvg.viewBox.baseVal.width;
        const ids = [...document.querySelectorAll('[id]')].map((element) => element.id);
        return {
          mobileVisible: visibleSvg.checkVisibility(),
          desktopHidden: !figure.querySelector(`[data-state="${initial}"][data-layout="desktop"]`).checkVisibility(),
          figureOverflow: body.scrollWidth - body.clientWidth,
          documentOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          minEffectiveFont: Math.min(...text.map((n) => parseFloat(getComputedStyle(n).fontSize) * scale)),
          compressedText: figure.querySelectorAll('[textLength],[lengthAdjust]').length,
          duplicateIds: ids.length - new Set(ids).size,
        };
      }, { sel: SFIG, initial: SINIT });
      check('J', '390px selects pre-rendered mobile SVG', sLayout.mobileVisible && sLayout.desktopHidden, JSON.stringify(sLayout));
      check('J', '390px stepper has no horizontal scroll', sLayout.figureOverflow <= 1 && sLayout.documentOverflow <= 1, JSON.stringify(sLayout));
      check('J', '390px effective rendered font is at least 11px', sLayout.minEffectiveFont >= 11, `min=${sLayout.minEffectiveFont}`);
      check('J', 'no secondary horizontal compression', sLayout.compressedText === 0);
      check('J', 'dual pre-render creates no duplicate DOM IDs', sLayout.duplicateIds === 0);
      const sMobileText = await sPanelText(sMobilePage, SINIT, 'mobile');
      check('J', '390px default mobile panel shows 559.6 / 1119.0 / 66.7 / 74.8',
        sMobileText.includes('559.6') && sMobileText.includes('1119.0') && sMobileText.includes('66.7') && sMobileText.includes('74.8'));
      for (let i = 0; i < SSTATES.length; i += 1) {
        await sRange(sMobilePage).fill(String(i));
        await sMobilePage.waitForTimeout(120);
        await sMobilePage.locator(SFIG).evaluate((el) => el.scrollIntoView({ block: 'center' }));
        await sMobilePage.locator(`${SFIG} .fig-body`).screenshot({ path: sShot(`mobile-${SSTATES[i]}`) });
      }
      await sClick(sMobilePage, 'reset');
      await sMobilePage.screenshot({ path: sShot('mobile-390'), fullPage: false });
      await sMobile.close();

      // K: no-JS initial state, details, print equivalence.
      const sNojs = await browser.newContext({ viewport: { width: 390, height: 844 }, javaScriptEnabled: false });
      const sNojsPage = await sNojs.newPage();
      await sNojsPage.goto(url, { waitUntil: 'load' });
      const sClosedScreen = await sNojsPage.evaluate((sel) => {
        const details = document.querySelector(`${sel} .fig-learning-equivalent`);
        return { open: details.open, visibleText: [...details.querySelectorAll('[data-text-state]')].filter((n) => n.checkVisibility()).length };
      }, SFIG);
      check('K', 'no-JS closed details hides textual states on screen', sClosedScreen.open === false && sClosedScreen.visibleText === 0, JSON.stringify(sClosedScreen));
      await sNojsPage.emulateMedia({ media: 'print' });
      const sPrintClosed = await sNojsPage.evaluate(({ sel, initial }) => {
        const details = document.querySelector(`${sel} .fig-learning-equivalent`);
        return {
          open: details.open,
          visibleText: [...details.querySelectorAll('[data-text-state]')].filter((n) => n.checkVisibility()).length,
          activeSvgVisible: document.querySelector(`${sel} [data-state="${initial}"][data-layout="mobile"]`).checkVisibility(),
        };
      }, { sel: SFIG, initial: SINIT });
      check('K', 'no-JS print from closed details exposes all 5 textual states', sPrintClosed.open === false && sPrintClosed.visibleText === SSTATES.length && sPrintClosed.activeSvgVisible, JSON.stringify(sPrintClosed));
      await sNojsPage.emulateMedia({ media: 'screen' });
      const sNojsState = await sNojsPage.evaluate(({ sel, initial, last }) => {
        const figure = document.querySelector(sel);
        const details = figure.querySelector('.fig-learning-equivalent');
        details.open = true;
        return {
          active: figure.dataset.active,
          mobileVisible: figure.querySelector(`[data-state="${initial}"][data-layout="mobile"]`).checkVisibility(),
          laterHidden: !figure.querySelector(`[data-state="${last}"][data-layout="mobile"]`).checkVisibility(),
          controlsHidden: !figure.querySelector('[data-learning-controls]').checkVisibility(),
          textStates: [...details.querySelectorAll('[data-text-state]')].filter((n) => n.checkVisibility()).length,
        };
      }, { sel: SFIG, initial: SINIT, last: SLAST });
      check('K', 'no-JS shows initial mobile wg1-softmax and hides later SVG', sNojsState.active === SINIT && sNojsState.mobileVisible && sNojsState.laterHidden, JSON.stringify(sNojsState));
      check('K', 'no-JS controls hidden and all 5 text states reachable', sNojsState.controlsHidden && sNojsState.textStates === SSTATES.length, JSON.stringify(sNojsState));
      await sNojsPage.emulateMedia({ media: 'screen' });
      await sNojsPage.setViewportSize({ width: 1440, height: 900 });
      const sNojsDesktop = await sNojsPage.evaluate(({ sel, initial }) => {
        const figure = document.querySelector(sel);
        return {
          desktopVisible: figure.querySelector(`[data-state="${initial}"][data-layout="desktop"]`).checkVisibility(),
          mobileHidden: !figure.querySelector(`[data-state="${initial}"][data-layout="mobile"]`).checkVisibility(),
        };
      }, { sel: SFIG, initial: SINIT });
      check('K', 'no-JS desktop selects the desktop pre-render', sNojsDesktop.desktopVisible && sNojsDesktop.mobileHidden, JSON.stringify(sNojsDesktop));
      await sNojs.close();

      // L: dark semantic tokens + evidence.
      const sDark = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: 'dark', reducedMotion: 'reduce' });
      const sDarkPage = await sDark.newPage();
      observe(sDarkPage);
      await sDarkPage.goto(url, { waitUntil: 'load' });
      const sDarkInk = await sDarkPage.evaluate((sel) => getComputedStyle(document.querySelector(sel)).getPropertyValue('--fig-ink').trim(), SFIG);
      check('L', 'dark mode inherits independently selected figure tokens', sDarkInk === '#f5f5f7', sDarkInk);
      await sDarkPage.locator(SFIG).evaluate((el) => el.scrollIntoView({ block: 'center' }));
      await sDarkPage.locator(`${SFIG} .fig-body`).screenshot({ path: sShot('dark-default') });
      await sRange(sDarkPage).fill('4');
      await sDarkPage.waitForTimeout(120);
      await sDarkPage.locator(`${SFIG} .fig-body`).screenshot({ path: sShot('dark-summary') });
      await sDark.close();

      // M: intermediate desktop widths keep effective text ≥11px without overflow.
      for (const width of [641, 660, 667, 680, 700, 720]) {
        const sMid = await browser.newContext({ viewport: { width, height: 900 }, reducedMotion: 'no-preference' });
        const sMidPage = await sMid.newPage();
        observe(sMidPage);
        await sMidPage.goto(url, { waitUntil: 'load' });
        const sm = await sMidPage.evaluate((sel) => {
          const figure = document.querySelector(sel);
          const svg = figure.querySelector(`[data-state="${figure.dataset.active}"][data-layout="desktop"] .fig-svg`);
          const scale = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
          const body = figure.querySelector('.fig-body');
          return {
            desktopVisible: svg.checkVisibility(),
            minFont: Math.min(...[...svg.querySelectorAll('text')].map((n) => parseFloat(getComputedStyle(n).fontSize) * scale)),
            figureOverflow: body.scrollWidth - body.clientWidth,
            documentOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
          };
        }, SFIG);
        check('M', `${width}px stepper desktop effective font is at least 11px`, sm.desktopVisible && sm.minFont >= 11, `min=${sm.minFont}`);
        check('M', `${width}px stepper has no horizontal overflow`, sm.figureOverflow <= 1 && sm.documentOverflow <= 1, JSON.stringify(sm));
        if (width === 667) {
          await sMidPage.locator(SFIG).evaluate((el) => el.scrollIntoView({ block: 'center' }));
          await sMidPage.locator(`${SFIG} .fig-body`).screenshot({ path: sShot('desktop-667') });
        }
        await sMid.close();
      }
    }
  } catch (error) {
    check('Z', 'browser flow completes', false, error.stack?.split('\n').slice(0, 3).join(' | ') ?? String(error));
  } finally {
    await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }

  check('Z', 'no uncaught page errors', pageErrors.length === 0, pageErrors.join(' | '));
  check('Z', 'no console errors', consoleErrors.length === 0, consoleErrors.join(' | '));
  const report = { tool: 'qa-learning-figure', fixture: 'real-route', route, kind: config.kind, url, checks, failures, pageErrors, consoleErrors };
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
