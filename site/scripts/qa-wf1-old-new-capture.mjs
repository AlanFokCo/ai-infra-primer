// W-F1 final review: comparable old/new full-page evidence for inference 4.1.
// Old page must already be served from the fixed baseline worktree at 7aadeb7
// (see task-3-report phase A). New page is served from the current site/dist.
//
// Usage (repo root):
//   node site/scripts/qa-wf1-old-new-capture.mjs \
//     [--old=http://localhost:4323/ai-infra-primer/inference/04-scheduling-and-batching/01-continuous-batching/] \
//     [--out=site/qa/wf1-old-new-capture.json]
//
// Outputs: site/qa/wf1-old-{desktop,mobile}-full.png and wf1-new-{desktop,mobile}-full.png.
import { chromium } from 'playwright';
import { createServer } from 'node:http';
import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const DIST = path.join(SITE, 'dist');
const BASE = '/ai-infra-primer';
const ROUTE = `${BASE}/inference/04-scheduling-and-batching/01-continuous-batching/`;
const OUT_DIR = path.join(SITE, 'qa');
const args = process.argv.slice(2);
const arg = (name, fallback) => {
  const hit = args.find((a) => a.startsWith(`--${name}=`));
  return hit ? hit.slice(name.length + 3) : fallback;
};
const OLD_URL = arg('old', `http://localhost:4323${ROUTE}`);
const OUT_JSON = path.resolve(process.cwd(), arg('out', 'site/qa/wf1-old-new-capture.json'));
const NEW_HTML = path.join(DIST, 'inference/04-scheduling-and-batching/01-continuous-batching/index.html');

if (!existsSync(NEW_HTML)) {
  console.error('[old-new] current dist missing; run `npm --prefix site run build:content && npm --prefix site run build`');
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
const NEW_URL = `http://127.0.0.1:${server.address().port}${ROUTE}`;

mkdirSync(OUT_DIR, { recursive: true });
const report = { tool: 'qa-wf1-old-new-capture', oldUrl: OLD_URL, newUrl: NEW_URL, captures: [] };
let browser;
try {
  browser = await chromium.launch({ channel: 'chrome' });
  console.log(`[old-new] browser=chromium version=${browser.version()}`);
  for (const side of [{ name: 'old', url: OLD_URL }, { name: 'new', url: NEW_URL }]) {
    for (const vp of [{ name: 'desktop', width: 1440, height: 900 }, { name: 'mobile', width: 390, height: 844 }]) {
      const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height }, reducedMotion: 'reduce' });
      const page = await ctx.newPage();
      const errors = [];
      page.on('pageerror', (error) => errors.push(String(error)));
      page.on('console', (msg) => { if (msg.type() === 'error') errors.push(msg.text()); });
      const response = await page.goto(side.url, { waitUntil: 'load', timeout: 30000 });
      await page.waitForTimeout(500);
      const metrics = await page.evaluate(() => ({
        title: document.title,
        bodyHeight: document.body.scrollHeight,
        documentWidth: document.documentElement.scrollWidth,
        hOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        hasStepper: !!document.querySelector('[data-learning-kind="stepper"]'),
        paragraphCount: document.querySelectorAll('article.prose p').length,
        textSample: document.querySelector('article.prose h2')?.textContent.trim().slice(0, 60) ?? '',
      }));
      const png = path.join(OUT_DIR, `wf1-${side.name}-${vp.name}-full.png`);
      await page.screenshot({ path: png, fullPage: true });
      report.captures.push({ side: side.name, viewport: vp, url: side.url, status: response?.status(), png, errors, metrics });
      console.log(`[old-new] ${side.name}/${vp.name} ${metrics.documentWidth}×${metrics.bodyHeight} stepper=${metrics.hasStepper} errors=${errors.length} → ${png}`);
      await ctx.close();
    }
  }
} catch (error) {
  report.error = String(error?.stack ?? error);
  console.error(`[old-new] FAIL: ${error?.message ?? error}`);
} finally {
  if (browser) await browser.close();
  await new Promise((resolve) => server.close(resolve));
}
mkdirSync(path.dirname(OUT_JSON), { recursive: true });
writeFileSync(OUT_JSON, `${JSON.stringify(report, null, 2)}\n`);
console.log(`[old-new] output → ${OUT_JSON}`);
process.exit(report.error ? 1 : 0);