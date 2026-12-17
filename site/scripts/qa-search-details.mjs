// W-F0 Task 4：搜索命中 → 查阅 details 揭示 端到端闸门（真实 Chrome / Playwright）。
// 用法：node scripts/qa-search-details.mjs [--out=<path>]
// 流程：构建 Pagefind 索引 → 在 models 2.3 章页搜索 b038b4974f26 → 选 gpu 6.3 结果 →
//       断言结果 URL 保留路径并携带 ?q=<trimmed query>（URL API），落地后 anchors details 打开、
//       SHA 可见且滚入视口、键盘焦点落在命中标记上。
// 另覆盖：全查询优先/空白分词回退匹配、无字面匹配时的可见回退区（鼠标 + 键盘 Enter）、
//       无 q 时默认关闭态、无查阅层页面早退（不装监听、不报错）。
// 断言失败 → exit 1；环境缺失（dist / Chrome / 索引构建失败）→ exit 2。
import { chromium } from 'playwright';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const BASE_URL = (process.env.QA_URL || 'http://localhost:4321/ai-infra-primer').replace(/\/+$/, '');
const SHA = 'b038b4974f26';
const TARGET = '/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/';
const ORIGIN = '/models/02-transformer-anatomy/03-attention-mechanism/';
const NO_MATCH = '绝无匹配的词';

const args = process.argv.slice(2);
const argVal = (name) => {
  const hit = args.find((a) => a.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : null;
};

const failures = [];
let checks = 0;
function check(phase, name, ok, detail = '') {
  checks += 1;
  if (ok) console.log(`[search] ok ${phase}/${name}`);
  else {
    failures.push({ phase, name, detail });
    console.error(`[search] FAIL ${phase}/${name}${detail ? `: ${detail}` : ''}`);
  }
}

if (!existsSync(path.join(SITE, 'dist/index.html'))) {
  console.error('[search] dist 缺失：先运行 npm run build');
  process.exit(2);
}
// astro build 会清空 dist：Pagefind 索引每次随本脚本重建（与 npm run qa 同口径）
try {
  execFileSync(path.join(SITE, 'node_modules/.bin/pagefind'), ['--site', 'dist'], { cwd: SITE, stdio: 'pipe' });
} catch (e) {
  console.error('[search] pagefind 索引构建失败：', e.message);
  process.exit(2);
}

let browser;
try {
  browser = await chromium.launch({ channel: 'chrome' });
} catch (e) {
  console.error(`[search] NOT VERIFIED: Chrome 不可用 — ${e.message.split('\n')[0]}`);
  process.exit(2);
}

const ctx = await browser.newContext({
  viewport: { width: 1440, height: 900 },
  reducedMotion: 'reduce', // 滚动取瞬时终态，与 qa-shots / 几何闸门口径一致
});
const page = await ctx.newPage();
const pageErrors = [];
const consoleErrors = [];
page.on('pageerror', (e) => pageErrors.push(String(e)));
page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });

// 落地态快照：一次 evaluate 取回全部断言量
function snapshot(sha) {
  const anchors = document.querySelector('details[data-reference="anchors"]');
  const prereq = document.querySelector('details[data-reference="prerequisites"]');
  const hit = document.querySelector('[data-search-hit]');
  const r = hit?.getBoundingClientRect();
  return {
    anchorsOpen: anchors?.open ?? null,
    prereqOpen: prereq?.open ?? null,
    hitExists: !!hit,
    hitHasSha: hit?.textContent?.includes(sha) ?? false,
    hitVisible: hit ? hit.checkVisibility() : false,
    hitInViewport: r ? r.height > 0 && r.top >= 0 && r.bottom <= innerHeight : false,
    hitTop: r ? Math.round(r.top) : null,
    scrollY: Math.round(scrollY),
    focusOnHit: !!hit && document.activeElement === hit,
    fallback: !!document.querySelector('[data-search-fallback]'),
  };
}

// ---- A：Pagefind 搜索 → gpu 6.3 结果 → 揭示 ----
try {
  await page.goto(BASE_URL + ORIGIN, { waitUntil: 'networkidle' });
  await page.click('[data-search-open]');
  await page.fill('[data-search-input]', SHA);
  const resultLink = page.locator('[data-search-results] a[href*="03-flashattention-kernel"]').first();
  await resultLink.waitFor({ state: 'visible', timeout: 20000 });
  const href = await resultLink.getAttribute('href');
  const u = new URL(href, page.url());
  const wantPath = new URL(BASE_URL + TARGET).pathname;
  check('A', '结果 URL 保留路径', u.pathname === wantPath, `pathname=${u.pathname}`);
  check('A', '结果 URL 携带 ?q=trimmed 查询', u.searchParams.get('q') === SHA, `q=${u.searchParams.get('q')}`);
  await resultLink.click();
  await page.waitForURL(`**${TARGET}**`, { timeout: 15000 });
  await page.waitForLoadState('networkidle');
  await page.evaluate(() => document.fonts.ready);
  check('A', '落地 URL 携带 ?q', new URL(page.url()).searchParams.get('q') === SHA, page.url());
  // 命中滚入视口（reduced-motion 下瞬时；仍轮询等待布局 settles）
  await page.waitForFunction(() => {
    const hit = document.querySelector('[data-search-hit]');
    if (!hit) return false;
    const r = hit.getBoundingClientRect();
    return r.height > 0 && r.top >= 0 && r.bottom <= innerHeight;
  }, null, { timeout: 5000 }).catch(() => {});
  const st = await page.evaluate(snapshot, SHA);
  check('A', 'anchors details 打开', st.anchorsOpen === true, JSON.stringify(st));
  check('A', 'prerequisites 保持关闭', st.prereqOpen === false);
  check('A', '命中标记存在且含 SHA', st.hitExists && st.hitHasSha);
  check('A', 'SHA 可见', st.hitVisible === true);
  check('A', 'SHA 滚入视口', st.hitInViewport && st.scrollY > 0, `top=${st.hitTop} scrollY=${st.scrollY}`);
  check('A', '键盘焦点落在命中', st.focusOnHit === true);
  check('A', '命中时无回退区', st.fallback === false);
  await page.screenshot({ path: path.join(SITE, 'qa/wf-task4-search-hit.png') });
  // 键盘：Tab 可离开命中（不圈死）；summary Enter 开合仍可用
  await page.keyboard.press('Tab');
  const moved = await page.evaluate(() => !document.activeElement?.hasAttribute('data-search-hit'));
  check('A', 'Tab 可离开命中', moved);
  // 键盘开合相对当前状态断言（RED 时 details 关闭、GREEN 时已打开，两态都必须可切换）
  const summary = page.locator('details[data-reference="anchors"] > summary');
  const initialOpen = await page.evaluate(() => document.querySelector('details[data-reference="anchors"]').open);
  await summary.focus();
  await page.keyboard.press('Enter');
  const flipped = await page.evaluate((init) => document.querySelector('details[data-reference="anchors"]').open === !init, initialOpen);
  await page.keyboard.press('Enter');
  const back = await page.evaluate((init) => document.querySelector('details[data-reference="anchors"]').open === init, initialOpen);
  check('A', 'summary 键盘开合仍可用（相对当前态）', flipped && back);
} catch (e) {
  check('A', '流程完成', false, e.message.split('\n')[0]);
}

// ---- B：全查询不中 → 空白分词回退匹配 ----
try {
  await page.goto(`${BASE_URL}${TARGET}?q=${encodeURIComponent(`无关词 ${SHA}`)}`, { waitUntil: 'networkidle' });
  await page.evaluate(() => document.fonts.ready);
  const st = await page.evaluate(snapshot, SHA);
  check('B', '分词回退打开 anchors 且 SHA 可见', st.anchorsOpen === true && st.hitHasSha && st.hitVisible && st.hitInViewport, JSON.stringify(st));
  check('B', '分词命中时无回退区', st.fallback === false);
} catch (e) {
  check('B', '流程完成', false, e.message.split('\n')[0]);
}

// ---- C：无字面匹配 → 可见回退区（手动披露链接，鼠标 + 键盘） ----
try {
  await page.goto(`${BASE_URL}${TARGET}?q=${encodeURIComponent(NO_MATCH)}`, { waitUntil: 'networkidle' });
  await page.locator('[data-search-fallback]').waitFor({ state: 'visible', timeout: 5000 }).catch(() => {});
  const st = await page.evaluate((q) => {
    const f = document.querySelector('[data-search-fallback]');
    const links = f ? [...f.querySelectorAll('a')] : [];
    const r = f?.getBoundingClientRect();
    return {
      exists: !!f,
      visible: f ? f.checkVisibility() : false,
      inViewport: r ? r.height > 0 && r.top >= 0 && r.bottom <= innerHeight : false,
      containsQuery: f?.textContent?.includes(q) ?? false,
      linkCount: links.length,
      hit: !!document.querySelector('[data-search-hit]'),
    };
  }, NO_MATCH);
  check('C', '回退区可见且在视口内', st.exists && st.visible && st.inViewport, JSON.stringify(st));
  check('C', '回退区含查询文本', st.containsQuery);
  check('C', '回退区提供两条手动披露链接', st.linkCount === 2, `linkCount=${st.linkCount}`);
  check('C', '无匹配时不打命中标记', !st.hit);
  await page.screenshot({ path: path.join(SITE, 'qa/wf-task4-search-fallback.png') });
  // 回退区缺失时短超时记失败，不挂 30s 默认超时
  let mouseOk = false;
  try {
    await page.locator('[data-search-fallback] a', { hasText: '锚点' }).click({ timeout: 3000 });
    mouseOk = await page.evaluate(() => document.querySelector('details[data-reference="anchors"]').open);
  } catch { /* 失败由下方 check 记录 */ }
  check('C', '鼠标点击回退链接打开 anchors', mouseOk);
  let kbOk = false;
  try {
    await page.locator('[data-search-fallback] a', { hasText: '前置知识' }).focus({ timeout: 3000 });
    await page.keyboard.press('Enter');
    kbOk = await page.evaluate(() => document.querySelector('details[data-reference="prerequisites"]').open);
  } catch { /* 失败由下方 check 记录 */ }
  check('C', '键盘 Enter 打开 prerequisites', kbOk);
} catch (e) {
  check('C', '流程完成', false, e.message.split('\n')[0]);
}

// ---- D：无 q 默认态 + 无查阅层页面早退 ----
try {
  await page.goto(BASE_URL + TARGET, { waitUntil: 'networkidle' });
  const st = await page.evaluate(() => ({
    closed: [...document.querySelectorAll('details[data-reference]')].every((d) => !d.open),
    noFallback: !document.querySelector('[data-search-fallback]'),
    noHit: !document.querySelector('[data-search-hit]'),
  }));
  check('D', '无 q 时默认关闭、无回退/命中', st.closed && st.noFallback && st.noHit, JSON.stringify(st));
  const errsBefore = pageErrors.length;
  await page.goto(`${BASE_URL}/models/?q=${SHA}`, { waitUntil: 'networkidle' });
  check('D', '无查阅层页面早退（无 JS 异常）', pageErrors.length === errsBefore);
} catch (e) {
  check('D', '流程完成', false, e.message.split('\n')[0]);
}

// ---- E：折叠块中的原生链接仍是 Tab 顺序的一部分 ----
try {
  const query = 'NVIDIA, PTX ISA';
  await page.goto(`${BASE_URL}${TARGET}?q=${encodeURIComponent(query)}`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => {
    const hit = document.querySelector('[data-search-hit]');
    return hit?.matches('a[href]') && hit.checkVisibility();
  }, null, { timeout: 5000 });
  const link = await page.evaluate(() => {
    const hit = document.querySelector('[data-search-hit]');
    return {
      isLink: hit?.matches('a[href]') ?? false,
      tabIndex: hit?.tabIndex ?? null,
      focused: document.activeElement === hit,
    };
  });
  check('E', '匹配链接保留原生可聚焦性', link.isLink && link.tabIndex === 0 && link.focused, JSON.stringify(link));
  await page.locator('details[data-reference="anchors"] > summary').focus();
  let reachedByTab = false;
  const tabStops = [];
  for (let index = 0; index < 16 && !reachedByTab; index += 1) {
    await page.keyboard.press('Tab');
    const stop = await page.evaluate(() => ({
      hit: document.activeElement?.hasAttribute('data-search-hit') ?? false,
      text: document.activeElement?.textContent?.trim().slice(0, 40) ?? '',
    }));
    tabStops.push(stop.text);
    reachedByTab = stop.hit;
  }
  check('E', 'Tab 键盘导航可到达折叠块匹配链接', reachedByTab, tabStops.join(' → '));
} catch (e) {
  check('E', '折叠链接键盘流程完成', false, e.message.split('\n')[0]);
}

check('F', '全程无未捕获 JS 异常', pageErrors.length === 0, pageErrors.join(' | '));

await ctx.close();
await browser.close();

const report = {
  tool: 'qa-search-details',
  baseUrl: BASE_URL,
  generatedAt: new Date().toISOString(),
  sha: SHA,
  target: TARGET,
  checks,
  failures,
  pageErrors,
  consoleErrors,
};
const outPath = argVal('out');
if (outPath) {
  const abs = path.resolve(process.cwd(), outPath);
  mkdirSync(path.dirname(abs), { recursive: true });
  writeFileSync(abs, JSON.stringify(report, null, 2) + '\n');
  console.log(`[search] 输出 → ${abs}`);
}
console.log(`[search] 检查=${checks} 失败=${failures.length} 未捕获异常=${pageErrors.length} 控制台错误=${consoleErrors.length}`);
process.exit(failures.length === 0 ? 0 : 1);
