// W-F0 Task 3：203 章首屏几何闸门（真实 Chrome / Playwright）。
// 用法：node scripts/qa-chapter-geometry.mjs --expect=legacy|new [--chapters=<dim/slug,…>] [--out=<path>] [--retries=0..3]
// 结构失败（HTTP / 横向溢出 / 主轨宽度与左缘 / 栏间交叠 / 布局断言）即 exit 1；
// firstParagraphVisible=false 不致命，但逐条写入输出供显式裁定，不许藏进平均数。
// 宽度/左缘/溢出容忍度沿用 qa-shots.mjs 的既有回归口径。
import { chromium } from 'playwright';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const BASE_URL = (process.env.QA_URL || 'http://localhost:4321/ai-infra-primer').replace(/\/+$/, '');

const args = process.argv.slice(2);
const argVal = (name) => {
  const hit = args.find((a) => a.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : null;
};

const expect = argVal('expect');
if (expect !== 'legacy' && expect !== 'new') {
  console.error('[geo] 用法：--expect=legacy|new [--chapters=<dim/slug,…>] [--out=<path>] [--retries=0..3]');
  process.exit(2);
}

// ---- 路由枚举：manifest 为唯一来源，203 章计数锁死 ----
const manifest = JSON.parse(readFileSync(path.join(SITE, 'src/generated/manifest.json'), 'utf8'));
const allRoutes = [];
for (const [dim, d] of Object.entries(manifest.dimensions)) {
  for (const part of d.parts) {
    for (const ch of part.chapters) allRoutes.push(`${dim}/${ch.slug}`);
  }
}
if (allRoutes.length !== 203 || manifest.stats.chapters !== 203) {
  console.error(`[geo] 章节计数异常：枚举 ${allRoutes.length} / manifest.stats ${manifest.stats.chapters}，期望 203`);
  process.exit(2);
}
let selected = allRoutes;
const chaptersArg = argVal('chapters');
if (chaptersArg) {
  const want = chaptersArg.split(',').map((s) => s.trim()).filter(Boolean);
  const unknown = want.filter((r) => !allRoutes.includes(r));
  if (unknown.length) {
    console.error(`[geo] 未知路由：${unknown.join(', ')}`);
    process.exit(2);
  }
  selected = allRoutes.filter((r) => want.includes(r));
}

const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];

// ---- 页内测量：一次 evaluate 取回全部几何量 ----
function measure() {
  const doc = document.documentElement;
  const art = document.querySelector('article.prose');
  const head = document.querySelector('.chapter-head .head-inner');
  const m = {
    scrollY: Math.round(scrollY),
    viewportHeight: innerHeight,
    hOverflow: doc.scrollWidth - doc.clientWidth,
    dossierCount: document.querySelectorAll('dl.dossier').length,
    articlePresent: !!art,
    headPresent: !!head,
    articleWidth: null,
    headDX: null,
    railOverlap: [],
    hookInHead: false,
    referenceKeys: [],
    detailsInProse: false,
    detailsBeforeContent: false,
    detailsClosedByDefault: false,
    keyboardOperable: null,
    firstParagraphVisible: false,
    firstParagraphTop: null,
    firstParagraphText: null,
    firstHeadingVisible: false,
  };
  const hook = document.querySelector('.chapter-head .ch-hook');
  m.hookInHead = !!hook && hook.textContent.trim().length > 0;
  const details = [...document.querySelectorAll('details[data-reference]')];
  m.referenceKeys = details.map((d) => d.getAttribute('data-reference'));
  if (art && head) {
    const a = art.getBoundingClientRect();
    const h = head.getBoundingClientRect();
    m.articleWidth = Math.round(a.width);
    m.headDX = Math.round(Math.abs(a.x - h.x));
    for (const [label, el] of [['toc', document.querySelector('.toc-rail')], ['nav', document.querySelector('.part-nav')]]) {
      if (!el) continue;
      const r = el.getBoundingClientRect();
      if (r.width > 0 && a.right > r.left + 1 && a.left < r.right - 1) m.railOverlap.push(label);
    }
    m.detailsInProse = details.length > 0 && details.every((d) => d.closest('article.prose[data-pagefind-body]') === art);
    // 「正文 slot 之前」：参照层必须是 article 首个元素子节点，且生成内容跟在其后
    const firstContent = [...art.children].find((el) => !el.matches('details[data-reference]') && !el.querySelector(':scope > details[data-reference]') && !el.matches('.chapter-reference-layer'));
    if (firstContent) {
      m.detailsBeforeContent = details.length > 0 && details.every((d) =>
        (d.compareDocumentPosition(firstContent) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0);
    }
    m.detailsClosedByDefault = details.length > 0 && details.every((d) => !d.open);
    const paras = [...art.querySelectorAll('p')].filter((p) => !p.closest('details[data-reference]'));
    const firstP = paras[0] || null;
    if (firstP) {
      const r = firstP.getBoundingClientRect();
      m.firstParagraphTop = Math.round(r.top);
      m.firstParagraphText = firstP.textContent.trim().slice(0, 40);
      m.firstParagraphVisible = r.height > 0 && r.top < innerHeight && r.bottom > 0;
    }
    const h2 = art.querySelector('h2');
    if (h2) {
      const r = h2.getBoundingClientRect();
      m.firstHeadingVisible = r.height > 0 && r.top < innerHeight && r.bottom > 0;
    }
  }
  return m;
}

// ---- 结构断言（两模式共用的既有回归口径） ----
function structuralFailures(vp, m, mode) {
  const bad = [];
  if (m.scrollY !== 0) bad.push(`scrollY=${m.scrollY}（首屏测量必须在滚动 0）`);
  if (!m.articlePresent || !m.headPresent) bad.push('缺少 article.prose 或 .chapter-head .head-inner');
  if (m.hOverflow > 1) bad.push(`文档横向溢出 ${m.hOverflow}px (>1)`);
  if (m.articlePresent && m.headPresent) {
    const expectW = vp.width > 960 ? 560 : vp.width - 2 * Math.min(48, Math.max(20, vp.width * 0.04));
    if (m.articleWidth < expectW - 4) bad.push(`正文宽 ${m.articleWidth}px < 期望 ${Math.round(expectW)}-4`);
    if (m.headDX > 2) bad.push(`正文与章头左缘错位 ${m.headDX}px (>2)`);
  }
  if (m.railOverlap.length) bad.push(`正文与侧栏交叠：${m.railOverlap.join(',')}`);
  if (mode === 'legacy') {
    if (m.dossierCount < 1) bad.push('legacy 结构缺失：dl.dossier 不存在');
  }
  if (mode === 'new') {
    if (m.dossierCount !== 0) bad.push(`dl.dossier 仍存在 ×${m.dossierCount}`);
    if (!m.hookInHead) bad.push('hook 不在 .chapter-head（.ch-hook 缺失或为空）');
    if (JSON.stringify(m.referenceKeys) !== JSON.stringify(['prerequisites', 'anchors'])) {
      bad.push(`参照 details 缺失/顺序错误：[${m.referenceKeys.join(',')}]`);
    }
    if (!m.detailsInProse) bad.push('details 不在 article.prose[data-pagefind-body] 内');
    if (!m.detailsBeforeContent) bad.push('details 不在生成正文之前');
    if (!m.detailsClosedByDefault) bad.push('details 默认未关闭');
    for (const key of ['prerequisites', 'anchors']) {
      if (!m.keyboardOperable?.[key]) {
        const detail = m.keyboardErrors?.[key] ? `：${m.keyboardErrors[key]}` : '';
        bad.push(`details[${key}] 键盘 Enter 开/关失败${detail}`);
      }
    }
  }
  return bad;
}

// new 模式：原生 details 必须可键盘开合（focus summary → Enter 开 → Enter 关）。
// 每次按键后等待预期状态，而不是立即读取事件尚未 settling 的 DOM。
async function keyboardCheck(page, m) {
  m.keyboardOperable = { prerequisites: false, anchors: false };
  m.keyboardErrors = {};
  for (const key of ['prerequisites', 'anchors']) {
    const selector = `details[data-reference="${key}"]`;
    const summary = page.locator(`${selector} > summary`);
    try {
      await summary.waitFor({ state: 'attached', timeout: 3000 });
      await summary.focus({ timeout: 3000 });
      await page.keyboard.press('Enter');
      await page.waitForFunction(
        (k) => document.querySelector(`details[data-reference="${k}"]`)?.open === true,
        key,
        { timeout: 3000 },
      );
      await page.keyboard.press('Enter');
      await page.waitForFunction(
        (k) => document.querySelector(`details[data-reference="${k}"]`)?.open === false,
        key,
        { timeout: 3000 },
      );
      m.keyboardOperable[key] = true;
    } catch (error) {
      m.keyboardOperable[key] = false;
      m.keyboardErrors[key] = String(error?.message ?? error).split('\n')[0];
    }
  }
}

const outPath = argVal('out');
const retriesValue = argVal('retries') ?? '1';
if (!/^[0-3]$/.test(retriesValue)) {
  console.error('[geo] --retries 必须是有界整数 0..3（默认 1；每次失败均有完整记录）');
  process.exit(2);
}
const maxAttempts = Number(retriesValue) + 1;
const results = [];
const attempts = [];

function emptyMetrics() {
  return {
    scrollY: 0,
    viewportHeight: 0,
    hOverflow: 0,
    dossierCount: 0,
    articlePresent: false,
    headPresent: false,
    articleWidth: null,
    headDX: null,
    railOverlap: [],
    hookInHead: false,
    referenceKeys: [],
    detailsInProse: false,
    detailsBeforeContent: false,
    detailsClosedByDefault: false,
    keyboardOperable: null,
    firstParagraphVisible: false,
    firstParagraphTop: null,
    firstParagraphText: null,
    firstHeadingVisible: false,
  };
}

// 每个 route/viewport/attempt 使用全新 context+page，避免长会话状态累积。
// 不等待 networkidle；静态文档、必需 DOM 与字体状态各有独立有界等待。
async function measureRoute(browser, vp, route, attempt) {
  const m = emptyMetrics();
  const failures = [];
  const consoleErrors = [];
  let context;
  try {
    context = await browser.newContext({
      viewport: { width: vp.width, height: vp.height },
      reducedMotion: 'reduce',
    });
    const page = await context.newPage();
    page.setDefaultTimeout(10000);
    page.on('console', (msg) => { if (msg.type() === 'error') consoleErrors.push(msg.text()); });
    page.on('pageerror', (error) => consoleErrors.push(String(error)));
    const resp = await page.goto(`${BASE_URL}/${route}/`, {
      waitUntil: 'domcontentloaded',
      timeout: 20000,
    });
    if (!resp || resp.status() !== 200) failures.push(`HTTP ${resp?.status()}`);
    await page.waitForFunction((mode) => {
      if (scrollY !== 0 || !document.querySelector('article.prose') || !document.querySelector('.chapter-head .head-inner')) return false;
      if (mode === 'legacy') return Boolean(document.querySelector('dl.dossier'));
      const details = [...document.querySelectorAll('details[data-reference]')];
      return details.map((d) => d.getAttribute('data-reference')).join(',') === 'prerequisites,anchors';
    }, expect, { timeout: 10000 });
    await page.waitForFunction(() => document.fonts.status === 'loaded', null, { timeout: 10000 });
    Object.assign(m, await page.evaluate(measure));
    if (expect === 'new') await keyboardCheck(page, m);
  } catch (error) {
    failures.push(`harness: ${String(error?.message ?? error).split('\n')[0]}`);
  } finally {
    if (context) {
      try { await context.close(); } catch (error) {
        failures.push(`context close: ${String(error?.message ?? error).split('\n')[0]}`);
      }
    }
  }
  failures.push(...structuralFailures(vp, m, expect));
  return { route, viewport: vp.name, attempt, metrics: m, structuralFailures: failures, consoleErrors };
}

const browser = await chromium.launch({ channel: 'chrome' });
try {
  for (const vp of VIEWPORTS) {
    for (const route of selected) {
      const history = [];
      for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
        const result = await measureRoute(browser, vp, route, attempt);
        history.push(result);
        attempts.push(result);
        if (result.structuralFailures.length === 0) {
          console.log(`[geo] ${vp.name} ${route} attempt=${attempt}/${maxAttempts} ok${result.metrics.firstParagraphVisible ? '' : ' (firstParagraphVisible=false)'}`);
          break;
        }
        console.error(`[geo] FAIL ${vp.name} ${route} attempt=${attempt}/${maxAttempts}: ${result.structuralFailures.join(' | ')}`);
      }
      const final = history[history.length - 1];
      const initialFailures = history[0].structuralFailures;
      const recovered = initialFailures.length > 0 && final.structuralFailures.length === 0;
      results.push({
        ...final,
        attempts: history.length,
        initialStructuralFailures: initialFailures,
        recoveredByRetry: recovered,
      });
      if (recovered) {
        console.error(`[geo] RETRY-RECOVERED ${vp.name} ${route}: attempts=${history.length}; initial=${initialFailures.join(' | ')}`);
      }
    }
  }
} finally {
  await browser.close();
}

const firstParagraphExceptions = results
  .filter((r) => r.metrics.articlePresent && !r.metrics.firstParagraphVisible)
  .map((r) => ({
    route: r.route,
    viewport: r.viewport,
    firstParagraphTop: r.metrics.firstParagraphTop,
    viewportHeight: r.metrics.viewportHeight,
    firstHeadingVisible: r.metrics.firstHeadingVisible,
    firstParagraphText: r.metrics.firstParagraphText,
  }));
const structuralFailureCount = results.reduce((sum, result) => sum + result.structuralFailures.length, 0);
const consoleErrorCount = results.reduce((sum, result) => sum + result.consoleErrors.length, 0);
const recoveredResults = results.filter((result) => result.recoveredByRetry).map((result) => ({
  route: result.route,
  viewport: result.viewport,
  attempts: result.attempts,
  initialStructuralFailures: result.initialStructuralFailures,
}));

const report = {
  tool: 'qa-chapter-geometry',
  expect,
  baseUrl: BASE_URL,
  generatedAt: new Date().toISOString(),
  viewports: VIEWPORTS,
  chapterCount: selected.length,
  measured: results.length,
  results,
  attempts,
  summary: {
    structuralFailures: structuralFailureCount,
    failedResults: results.filter((r) => r.structuralFailures.length).map((r) => `${r.viewport} ${r.route}`),
    firstParagraphFalseCount: firstParagraphExceptions.length,
    firstParagraphExceptions,
    consoleErrorCount,
    retryPolicy: { retries: maxAttempts - 1, maxAttempts, isolatedContextPerAttempt: true, waitUntil: 'domcontentloaded+required-dom+fonts' },
    attemptCount: attempts.length,
    retryCount: attempts.length - results.length,
    recoveredResults,
    attemptConsoleErrorCount: attempts.reduce((sum, result) => sum + result.consoleErrors.length, 0),
  },
};
if (outPath) {
  const abs = path.resolve(process.cwd(), outPath);
  mkdirSync(path.dirname(abs), { recursive: true });
  writeFileSync(abs, JSON.stringify(report, null, 2) + '\n');
  console.log(`[geo] 输出 → ${abs}`);
}
console.log(`[geo] expect=${expect} 章=${selected.length} 测量=${results.length} 尝试=${attempts.length} 重试=${attempts.length - results.length} 恢复=${recoveredResults.length} 最终结构失败=${structuralFailureCount} firstParagraphVisible=false=${firstParagraphExceptions.length} 控制台错误=${consoleErrorCount}`);
for (const e of firstParagraphExceptions) {
  console.log(`[geo] 首段不可见待裁定：${e.viewport} ${e.route} top=${e.firstParagraphTop} vh=${e.viewportHeight} h2可见=${e.firstHeadingVisible}`);
}
process.exit(structuralFailureCount === 0 ? 0 : 1);