// W-F0 Task 4：打印等价闸门 —— 查阅 details 的内容必须印得出来（spec §5.1 / Review Focus 5）。
// 用法：node scripts/qa-print-details.mjs --browser=chromium|firefox|webkit [--out=<path>]
// chromium 走本地 Chrome channel（与 qa-shots / 几何闸门同口径）；firefox/webkit 走 Playwright 自带构建。
// 覆盖：
//   A no-JS 打印：javaScriptEnabled:false（先验证页面脚本确未运行）→ screen 媒体下内容必须隐藏（对照），
//     print 媒体下两个 details 内容必须可见（chapter.css 的 details::details-content 规则），open 属性保持 false。
//     测量走 Playwright utility world（非页面 JS）；页面自身脚本被禁由 SearchBox 浮层位置标记验证。
//   B JS 开合还原：beforeprint 全开并快照原开/闭态，afterprint 逐元素精确还原（4 种状态组合）；
//     孤立 afterprint 不改状态；print 媒体 + beforeprint 下内容可见；
//     Chromium 另跑真实 page.pdf() 往返（beforeprint/afterprint 真实触发计数 + 状态还原 + PDF 产物）。
// 浏览器不可用 → 打印 NOT VERIFIED 并 exit 2（不静默跳过、不虚报跨浏览器等价；W-F1 不得据此开工）。
// 断言失败 → exit 1；全部通过 → exit 0。
import { chromium, firefox, webkit } from 'playwright';
import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const BASE_URL = (process.env.QA_URL || 'http://localhost:4321/ai-infra-primer').replace(/\/+$/, '');
const TARGET = '/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/';

const args = process.argv.slice(2);
const argVal = (name) => {
  const hit = args.find((a) => a.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : null;
};
const name = argVal('browser') || 'chromium';
if (!['chromium', 'firefox', 'webkit'].includes(name)) {
  console.error('[print] 用法：--browser=chromium|firefox|webkit [--out=<path>]');
  process.exit(2);
}

const failures = [];
const notVerified = [];
let checks = 0;
function check(phase, label, ok, detail = '') {
  checks += 1;
  if (ok) console.log(`[print] ok ${phase}/${label}`);
  else {
    failures.push({ phase, label, detail });
    console.error(`[print] FAIL ${phase}/${label}${detail ? `: ${detail}` : ''}`);
  }
}

const types = { chromium, firefox, webkit };
let browser;
try {
  browser = await types[name].launch(name === 'chromium' ? { channel: 'chrome' } : {});
} catch (e) {
  console.log(`[print] NOT VERIFIED: ${name} 不可用 — ${e.message.split('\n')[0]}`);
  process.exit(2);
}
console.log(`[print] browser=${name} version=${browser.version()}`);
mkdirSync(path.join(SITE, 'qa'), { recursive: true });

// ---- A：no-JS 打印（页面脚本禁跑；CSS 必须独立成立） ----
try {
  const ctx = await browser.newContext({ javaScriptEnabled: false, viewport: { width: 1440, height: 900 } });
  const page = await ctx.newPage();
  await page.goto(BASE_URL + TARGET, { waitUntil: 'networkidle' });
  // 页面脚本确未运行的标记：SearchBox 内联脚本会把浮层挪到 body；no-JS 下应留在 header。
  // （addInitScript/evaluate 属 Playwright 注入的 utility world，不受页面脚本禁用影响。）
  const guard = await page.evaluate(() => document.querySelector('[data-search-overlay]')?.parentElement?.tagName);
  check('A', 'no-JS 生效（页面脚本未运行）', guard === 'HEADER', `overlay parent=${guard}`);
  await page.emulateMedia({ media: 'screen' });
  const screen = await page.evaluate(() => [...document.querySelectorAll('details[data-reference]')].map((d) => ({
    key: d.dataset.reference, open: d.open, visible: d.querySelector('.reference-body').checkVisibility(),
  })));
  check('A', 'screen 媒体下两内容隐藏（默认关闭对照）', screen.length === 2 && screen.every((s) => !s.open && !s.visible), JSON.stringify(screen));
  await page.emulateMedia({ media: 'print' });
  const print = await page.evaluate(() => [...document.querySelectorAll('details[data-reference]')].map((d) => ({
    key: d.dataset.reference, open: d.open,
    visible: d.querySelector('.reference-body').checkVisibility(),
    summaryVisible: d.querySelector('summary').checkVisibility(),
  })));
  check('A', 'print 媒体下两内容可见', print.length === 2 && print.every((s) => s.visible && s.summaryVisible), JSON.stringify(print));
  check('A', '打印可见性来自 CSS 而非 open 属性', print.length === 2 && print.every((s) => !s.open));
  await page.screenshot({ path: path.join(SITE, `qa/wf-task4-print-nojs-${name}.png`) });
  await ctx.close();
} catch (e) {
  // 浏览器可用但 no-JS 测量不可行（如 utility world 亦被禁）：记 NOT VERIFIED，不假 PASS、不静默跳过
  notVerified.push({ phase: 'A', browser: name, reason: e.message.split('\n')[0] });
  console.log(`[print] NOT VERIFIED A/no-JS 打印（${name}）：${e.message.split('\n')[0]}`);
}

// ---- B：JS beforeprint/afterprint 开合还原 ----
try {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
  const page = await ctx.newPage();
  await page.goto(BASE_URL + TARGET, { waitUntil: 'networkidle' });
  const combos = [[true, false], [false, true], [false, false], [true, true]];
  for (const [pOpen, aOpen] of combos) {
    const r = await page.evaluate(([po, ao]) => {
      const p = document.querySelector('details[data-reference="prerequisites"]');
      const a = document.querySelector('details[data-reference="anchors"]');
      p.open = po; a.open = ao;
      dispatchEvent(new Event('beforeprint'));
      const during = [p.open, a.open];
      dispatchEvent(new Event('afterprint'));
      const after = [p.open, a.open];
      return { during, after };
    }, [pOpen, aOpen]);
    check('B', `beforeprint 全开（原态 ${pOpen},${aOpen}）`, r.during.every(Boolean), JSON.stringify(r));
    check('B', `afterprint 精确还原（原态 ${pOpen},${aOpen}）`, r.after[0] === pOpen && r.after[1] === aOpen, JSON.stringify(r));
  }
  const idle = await page.evaluate(() => {
    const p = document.querySelector('details[data-reference="prerequisites"]');
    const a = document.querySelector('details[data-reference="anchors"]');
    p.open = true; a.open = false;
    dispatchEvent(new Event('afterprint'));
    return [p.open, a.open];
  });
  check('B', '孤立 afterprint 不改状态', idle[0] === true && idle[1] === false, JSON.stringify(idle));
  await page.emulateMedia({ media: 'print' });
  const vis = await page.evaluate(() => {
    dispatchEvent(new Event('beforeprint'));
    const out = [...document.querySelectorAll('details[data-reference]')].map((d) => d.querySelector('.reference-body').checkVisibility());
    return out;
  });
  check('B', 'print 媒体 + JS 展开下内容可见', vis.length === 2 && vis.every(Boolean), JSON.stringify(vis));
  await page.screenshot({ path: path.join(SITE, `qa/wf-task4-print-js-${name}.png`) });
  const restored = await page.evaluate(() => {
    dispatchEvent(new Event('afterprint'));
    return [...document.querySelectorAll('details[data-reference]')].map((d) => d.open);
  });
  check('B', '截图后 afterprint 还原（原态 true,false）', restored[0] === true && restored[1] === false, JSON.stringify(restored));
  await page.emulateMedia({ media: 'screen' });
  if (name === 'chromium') {
    // 真实打印往返：page.pdf() 触发浏览器原生 beforeprint/afterprint（非合成事件）
    await page.evaluate(() => {
      const p = document.querySelector('details[data-reference="prerequisites"]');
      const a = document.querySelector('details[data-reference="anchors"]');
      p.open = true; a.open = false;
      window.__bp = 0; window.__ap = 0;
      addEventListener('beforeprint', () => { window.__bp += 1; });
      addEventListener('afterprint', () => { window.__ap += 1; });
    });
    const pdf = await page.pdf({ format: 'A4', printBackground: true });
    const post = await page.evaluate(() => ({
      bp: window.__bp, ap: window.__ap,
      states: [...document.querySelectorAll('details[data-reference]')].map((d) => d.open),
    }));
    check('B', '真实 pdf 往返触发 beforeprint/afterprint', post.bp >= 1 && post.ap >= 1, JSON.stringify(post));
    check('B', '真实打印后状态还原（true,false）', post.states[0] === true && post.states[1] === false, JSON.stringify(post));
    check('B', 'PDF 产物非空', pdf.length > 10000, `${pdf.length} bytes`);
    writeFileSync(path.join(SITE, 'qa/wf-task4-print-js.pdf'), pdf);
  }
  await ctx.close();
} catch (e) {
  check('B', '流程完成', false, e.message.split('\n')[0]);
}

await browser.close();

const report = {
  tool: 'qa-print-details',
  browser: name,
  baseUrl: BASE_URL,
  generatedAt: new Date().toISOString(),
  checks,
  failures,
  notVerified,
};
const outPath = argVal('out');
if (outPath) {
  const abs = path.resolve(process.cwd(), outPath);
  mkdirSync(path.dirname(abs), { recursive: true });
  writeFileSync(abs, JSON.stringify(report, null, 2) + '\n');
  console.log(`[print] 输出 → ${abs}`);
}
console.log(`[print] browser=${name} 检查=${checks} 失败=${failures.length} NOT_VERIFIED=${notVerified.length}`);
process.exit(failures.length > 0 ? 1 : notVerified.length > 0 ? 2 : 0);
