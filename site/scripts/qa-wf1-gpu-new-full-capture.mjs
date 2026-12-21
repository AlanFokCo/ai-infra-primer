// W-F1 GPU 6.3: comparable full-page evidence, fixed baseline vs current branch.
// The old baseline evidence (site/qa/wf1-gpu-old-{desktop,mobile}-full.png and
// wf1-gpu-old-capture.json) was captured from the 7aadeb7 worktree preview on :4323.
// This script captures the current built site with the same chunk-and-stitch method
// and merges both metadata sets into wf1-gpu-old-new-capture.json.
//
// Usage (repo root, fresh build required):
//   npm --prefix site run build:content && npm --prefix site run build
//   node site/scripts/qa-wf1-gpu-new-full-capture.mjs
//
// Chromium fullPage screenshots repeat content beyond ~8192 CSS px, so viewport
// chunks are scrolled and stitched with sharp. Sticky chrome is made static and
// the reading-progress bar hidden in both old and new captures; content layout is
// otherwise unchanged. Old-mobile KaTeX horizontal overflow is a pre-existing
// baseline limitation, reported rather than repaired by this pilot.
import { createRequire } from 'node:module';
import { createServer } from 'node:http';
import { execFileSync } from 'node:child_process';
import { chromium } from 'playwright';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const require = createRequire(path.join(path.dirname(fileURLToPath(import.meta.url)), '../package.json'));
const sharp = require('sharp');
const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const ROOT = path.dirname(SITE);
const DIST = path.join(SITE, 'dist');
const BASE = '/ai-infra-primer';
const ROUTE = `${BASE}/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/`;
const OUT_DIR = path.join(SITE, 'qa');
const CHUNK_DIR = path.join(OUT_DIR, 'wf1-gpu-new-chunks');
const OLD_JSON = path.join(OUT_DIR, 'wf1-gpu-old-capture.json');
const BUILT_HTML = path.join(DIST, 'gpu/06-low-precision-attention-kernels/03-flashattention-kernel/index.html');
const GENERATED_MD = path.join(SITE, 'src/generated/chapters/gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md');
const EXPECTED_BASELINE = '7aadeb7a0d811a236cf440fa2574dd157828721a';
const TASK_BASE = '9b8377a52ce98b7455e0e5653b3efa73737bb394';

const args = process.argv.slice(2);
const arg = (name) => args.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3) ?? null;

if (!existsSync(BUILT_HTML)) {
  console.error('[new-full] current dist missing; run `npm --prefix site run build:content` then `npm --prefix site run build`');
  process.exit(2);
}
if (existsSync(GENERATED_MD) && statSync(GENERATED_MD).mtimeMs > statSync(BUILT_HTML).mtimeMs) {
  console.error('[new-full] STALE DIST: generated chapter is newer than the built page; run `npm --prefix site run build:content && npm --prefix site run build`');
  process.exit(2);
}
if (!existsSync(OLD_JSON)) {
  console.error('[new-full] old baseline metadata missing; expected site/qa/wf1-gpu-old-capture.json');
  process.exit(2);
}

const branchSha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim();
if (!/^[0-9a-f]{40}$/.test(branchSha)) {
  console.error(`[new-full] cannot resolve current branch SHA (${branchSha})`);
  process.exit(2);
}
const expectedBranch = arg('expect-branch');
if (expectedBranch && expectedBranch !== branchSha) {
  console.error(`[new-full] branch SHA mismatch: expected ${expectedBranch}, got ${branchSha}`);
  process.exit(2);
}
try {
  execFileSync('git', ['merge-base', '--is-ancestor', TASK_BASE, branchSha], { cwd: ROOT, stdio: 'pipe' });
} catch {
  console.error(`[new-full] current HEAD ${branchSha} is not a descendant of Task 4 base ${TASK_BASE}`);
  process.exit(2);
}

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf', '.ico': 'image/x-icon', '.webp': 'image/webp',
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
rmSync(CHUNK_DIR, { recursive: true, force: true });
mkdirSync(CHUNK_DIR, { recursive: true });
const oldMeta = JSON.parse(readFileSync(OLD_JSON, 'utf8'));
if (oldMeta.baselineSha !== EXPECTED_BASELINE) {
  console.error(`[new-full] old metadata baseline SHA mismatch: expected ${EXPECTED_BASELINE}, got ${oldMeta.baselineSha}`);
  process.exit(2);
}
const VIEWPORTS = [
  ['desktop', { width: 1440, height: 900 }, 'wf1-gpu-new-desktop-full.png'],
  ['mobile', { width: 390, height: 844 }, 'wf1-gpu-new-mobile-full.png'],
];
const meta = { tool: 'qa-wf1-gpu-new-full-capture', taskBaseSha: TASK_BASE, branchSha, url: PAGE_URL, capturedAt: new Date().toISOString(), captureMethod: 'viewport-chunks-stitched', captures: [], errors: [] };

const browser = await chromium.launch({ channel: 'chrome' });
console.log(`[new-full] browser=chromium version=${browser.version()}`);
try {
  for (const [name, viewport, file] of VIEWPORTS) {
    const ctx = await browser.newContext({ viewport, deviceScaleFactor: 1, reducedMotion: 'reduce' });
    const page = await ctx.newPage();
    const consoleErrors = [];
    const pageErrors = [];
    const failedRequests = [];
    const badResponses = [];
    page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
    page.on('pageerror', (e) => pageErrors.push(String(e)));
    page.on('requestfailed', (r) => failedRequests.push(`${r.url()} :: ${r.failure()?.errorText}`));
    page.on('response', (r) => { if (r.status() >= 400) badResponses.push(`${r.status()} ${r.url()}`); });

    const resp = await page.goto(PAGE_URL, { waitUntil: 'networkidle', timeout: 90000 });
    await page.evaluate(async () => { await document.fonts.ready; });
    await page.addStyleTag({ content: 'header.site-header, nav.part-nav, nav.toc-rail { position: static !important; top: auto !important; } .reading-progress { display: none !important; }' });
    await page.evaluate(async () => {
      for (let y = 0; y < document.body.scrollHeight; y += innerHeight) {
        scrollTo(0, y);
        await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 20)));
      }
      scrollTo(0, document.body.scrollHeight);
    });
    await page.waitForTimeout(500);
    await page.evaluate(async () => {
      await Promise.all([...document.images].map((img) => (img.complete ? null : new Promise((resolve) => { img.onload = img.onerror = resolve; }))));
      scrollTo(0, 0);
    });
    await page.waitForTimeout(300);

    const info = await page.evaluate(() => ({
      title: document.title,
      h1: document.querySelector('h1')?.textContent?.trim() ?? null,
      docHeight: document.documentElement.scrollHeight,
      docScrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
      learningSpecCount: document.querySelectorAll('[data-learning-spec]').length,
      learningKindCount: document.querySelectorAll('[data-learning-kind]').length,
      stepperCount: document.querySelectorAll('[data-learning-kind="stepper"]').length,
      parametersCount: document.querySelectorAll('[data-learning-kind="parameters"]').length,
      staticFigureCount: document.querySelectorAll('figure.fig-sig').length,
    }));
    const status = resp?.status() ?? null;
    if (status !== 200) throw new Error(`${name}: expected HTTP 200, got ${status}`);
    if (info.learningSpecCount !== 2 || info.stepperCount !== 1 || info.parametersCount !== 1) {
      throw new Error(`${name}: expected learningSpec=2, stepper=1, parameters=1; got ${info.learningSpecCount}/${info.stepperCount}/${info.parametersCount}`);
    }

    const vh = viewport.height;
    const docHeight = info.docHeight;
    const chunks = [];
    let idx = 0;
    for (let y = 0; y < docHeight; y += vh) {
      const scrollY = Math.min(y, Math.max(0, docHeight - vh));
      const actualY = await page.evaluate((sy) => { scrollTo(0, sy); return Math.round(scrollY); }, scrollY);
      await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      await page.waitForTimeout(60);
      const p = path.join(CHUNK_DIR, `${name}-${String(idx).padStart(3, '0')}.png`);
      await page.screenshot({ path: p, fullPage: false });
      const coveredTop = y;
      const topInShot = coveredTop - scrollY;
      const remain = Math.min(vh, docHeight - coveredTop);
      chunks.push({ path: p, left: 0, top: coveredTop, extractTop: topInShot, extractHeight: remain, scrollY, actualY });
      idx += 1;
    }

    const layers = [];
    for (const c of chunks) {
      if (c.extractTop === 0 && c.extractHeight === vh) { layers.push({ input: c.path, left: c.left, top: c.top }); continue; }
      const buf = await sharp(c.path).extract({ left: 0, top: c.extractTop, width: viewport.width, height: c.extractHeight }).png().toBuffer();
      const cropped = path.join(CHUNK_DIR, `${name}-last.png`);
      writeFileSync(cropped, buf);
      layers.push({ input: cropped, left: 0, top: c.top });
    }
    const outPath = path.join(OUT_DIR, file);
    await sharp({ create: { width: viewport.width, height: docHeight, channels: 3, background: '#ffffff' } })
      .composite(layers).png({ compressionLevel: 6 }).toFile(outPath);
    const outMeta = await sharp(outPath).metadata();

    meta.captures.push({
      name, viewport, deviceScaleFactor: 1, fullPage: true, captureMethod: 'viewport-chunks-stitched',
      screenshot: outPath, imageWidth: outMeta.width, imageHeight: outMeta.height,
      chunkCount: chunks.length, httpStatus: resp?.status() ?? null, ...info,
      consoleErrors, pageErrors, failedRequests, badResponses,
      captureNotes: [
        'Tall pages (>8192 CSS px) repeat content in Chromium fullPage screenshots; captured via viewport-size scroll chunks and stitched with sharp.',
        'For the stitched capture, sticky chrome (site header, part-nav, toc-rail) was made static and the fixed .reading-progress bar was hidden; content layout unchanged.',
        'Current branch page carries both learning figures (parameters + stepper); baseline had none.',
      ],
    });
    if (consoleErrors.length || pageErrors.length || failedRequests.length || badResponses.length) {
      meta.errors.push({ name, consoleErrors, pageErrors, failedRequests, badResponses });
    }
    console.log(`[new-full] ${name} ${outMeta.width}x${outMeta.height} chunks=${chunks.length} status=${resp?.status()} errors=${consoleErrors.length + pageErrors.length + failedRequests.length + badResponses.length} stepper=${info.stepperCount} parameters=${info.parametersCount}`);
    await ctx.close();
  }
} finally {
  await browser.close();
  await new Promise((resolve) => server.close(resolve));
}

const oldByViewport = Object.fromEntries((oldMeta.captures ?? []).map((c) => [c.name, c]));
const newByViewport = Object.fromEntries(meta.captures.map((c) => [c.name, c]));
const combined = {
  tool: 'qa-wf1-gpu-old-new-full-capture',
  baselineSha: oldMeta.baselineSha,
  oldCapturedAt: oldMeta.capturedAt,
  newCapturedAt: meta.capturedAt,
  oldUrl: oldMeta.url,
  newUrl: meta.url,
  captureMethod: 'viewport-chunks-stitched (both sides)',
  comparison: VIEWPORTS.map(([name]) => {
    const old = oldByViewport[name] ?? null;
    const now = newByViewport[name] ?? null;
    return {
      viewport: name,
      old: old && { screenshot: old.screenshot, imageHeight: old.imageHeight, docHeight: old.docHeight, docScrollWidth: old.docScrollWidth, clientWidth: old.clientWidth, stepperCount: old.stepperCount, learningSpecCount: old.learningSpecCount, errors: old.consoleErrors.length + old.pageErrors.length + old.failedRequests.length + old.badResponses.length },
      new: now && { screenshot: now.screenshot, imageHeight: now.imageHeight, docHeight: now.docHeight, docScrollWidth: now.docScrollWidth, clientWidth: now.clientWidth, stepperCount: now.stepperCount, parametersCount: now.parametersCount, learningSpecCount: now.learningSpecCount, errors: now.consoleErrors.length + now.pageErrors.length + now.failedRequests.length + now.badResponses.length },
      heightDelta: old && now ? now.docHeight - old.docHeight : null,
      widthDelta: old && now ? now.docScrollWidth - old.docScrollWidth : null,
    };
  }),
  old: oldMeta,
  new: meta,
};
writeFileSync(path.join(OUT_DIR, 'wf1-gpu-new-capture.json'), `${JSON.stringify(meta, null, 2)}\n`);
writeFileSync(path.join(OUT_DIR, 'wf1-gpu-old-new-capture.json'), `${JSON.stringify(combined, null, 2)}\n`);
console.log(`[new-full] new metadata → site/qa/wf1-gpu-new-capture.json`);
console.log(`[new-full] old/new metadata → site/qa/wf1-gpu-old-new-capture.json`);
console.log(`[new-full] errors=${meta.errors.length}`);
process.exit(meta.errors.length ? 1 : 0);
