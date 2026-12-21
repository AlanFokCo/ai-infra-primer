// W-F1 GPU Task 2: independent expected-value tests for the shared-compute tile-budget
// parameter figure. Golden numbers are pinned verbatim from the task brief AND
// independently recomputed from the chapter formulas inside this file — never read
// back from the implementation. SVG/text/spec values must equal a fresh compute call.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import {
  computeFaTileBudget,
  computeFaTileBudgetState,
  faTileBudgetStates,
} from '../scripts/lib/figures/learning/fa-tile-budget.mjs';
import { FIGURES } from '../scripts/lib/figures/gpu-p06.mjs';
import { emitLearningFigure } from '../scripts/lib/learning-figure.mjs';
import { renderRegisteredFigure } from '../scripts/lib/figure-routing.mjs';

const identity = (svg) => svg;
const SLUG = '06-low-precision-attention-kernels/03-flashattention-kernel';
const pilot = FIGURES.find((fig) => fig.dim === 'gpu' && fig.slug === SLUG && fig.svg.name === 'faTileBudget');

/* ---- Step 1: exact golden presets (verbatim from the brief) ---- */

const GOLDEN = [
  { id: 'tm64-tn64', tm: 64, tn: 64, sharedKiB: 48, accumRegs: 96, pRegs: 16, auxRegs: 28, totalRegs: 140, remainingRegs: 115, valid: true },
  { id: 'tm128-tn64', tm: 128, tn: 64, sharedKiB: 64, accumRegs: 192, pRegs: 32, auxRegs: 28, totalRegs: 252, remainingRegs: 3, valid: true },
  { id: 'tm192-tn64', tm: 192, tn: 64, sharedKiB: 80, accumRegs: 288, pRegs: 48, auxRegs: 28, totalRegs: 364, remainingRegs: -109, valid: false },
  { id: 'tm128-tn128', tm: 128, tn: 128, sharedKiB: 96, accumRegs: 256, pRegs: 64, auxRegs: 28, totalRegs: 348, remainingRegs: -93, valid: false },
];

// Independent recomputation from the chapter §3 formulas (fixed FA2 teaching base:
// d_head=128, bf16 bytes=2, n_th=128, R_aux=28; H100 opt-in shared 232448 B, 255 regs/thread).
function expected({ tm, tn }) {
  const sharedBytes = (tm + 2 * tn) * 128 * 2; // K and V are two separate tiles (coefficient 2)
  const accumRegs = (tm * (128 + tn)) / 128; // acc_o + acc_s, fp32, per thread
  const pRegs = (tm * tn) / (2 * 128); // P bf16: 2 elements per register
  const totalRegs = accumRegs + pRegs + 28;
  const remainingRegs = 255 - totalRegs;
  const binding = totalRegs / 255 >= sharedBytes / 232448 ? 'register' : 'shared';
  const valid = totalRegs <= 255 && sharedBytes <= 232448;
  return {
    sharedBytes, sharedKiB: sharedBytes / 1024, accumRegs, pRegs, auxRegs: 28,
    totalRegs, remainingRegs, binding, valid,
  };
}

test('computeFaTileBudget pins the four brief golden states exactly', () => {
  for (const g of GOLDEN) {
    const actual = computeFaTileBudget({ tm: g.tm, tn: g.tn });
    assert.equal(actual.sharedKiB, g.sharedKiB, `${g.id} sharedKiB`);
    assert.equal(actual.sharedBytes, g.sharedKiB * 1024, `${g.id} sharedBytes`);
    assert.equal(actual.accumRegs, g.accumRegs, `${g.id} accumRegs`);
    assert.equal(actual.pRegs, g.pRegs, `${g.id} pRegs`);
    assert.equal(actual.auxRegs, g.auxRegs, `${g.id} auxRegs`);
    assert.equal(actual.totalRegs, g.totalRegs, `${g.id} totalRegs`);
    assert.equal(actual.remainingRegs, g.remainingRegs, `${g.id} remainingRegs`);
    assert.equal(actual.valid, g.valid, `${g.id} valid`);
    assert.equal(actual.binding, 'register', `${g.id} binding`);
  }
});

test('every preset independently recomputes from the chapter formulas (no hardcoded copy)', () => {
  for (const g of GOLDEN) {
    assert.deepEqual(computeFaTileBudget({ tm: g.tm, tn: g.tn }), expected(g), g.id);
  }
  // Default base is exactly d_head=128, bytes=2, n_th=128, raux=28.
  assert.deepEqual(
    computeFaTileBudget({ tm: 128, tn: 64 }),
    computeFaTileBudget({ tm: 128, tn: 64, dhead: 128, bytes: 2, nth: 128, raux: 28 }),
  );
});

test('K and V are counted separately: coefficient 2, not a single merged KV tile', () => {
  const d = computeFaTileBudget({ tm: 64, tn: 64 });
  assert.equal(d.sharedBytes, (64 + 64 + 64) * 128 * 2); // Q + K + V
  assert.notEqual(d.sharedBytes, (64 + 64) * 128 * 2); // merged-KV undercount is forbidden
  const def = computeFaTileBudget({ tm: 128, tn: 64 });
  assert.equal(def.sharedBytes, 65536); // (128 + 2*64) * 128 * 2
  // Doubling T_N adds two tiles (K and V), not one.
  const wide = computeFaTileBudget({ tm: 128, tn: 128 });
  assert.equal(wide.sharedBytes - def.sharedBytes, 2 * 64 * 128 * 2);
});

test('binding follows normalized utilization and validity requires both limits', () => {
  // All four presets are register-bound by normalized utilization total/255 vs shared/232448.
  for (const g of GOLDEN) {
    const d = computeFaTileBudget({ tm: g.tm, tn: g.tn });
    assert.ok(d.totalRegs / 255 > d.sharedBytes / 232448, `${g.id} register utilization must dominate`);
    assert.equal(d.binding, 'register');
  }
  // Rule probes beyond the presets (pure function only; the UI exposes no such inputs):
  // small T_M with a huge T_N makes shared the binding budget.
  const sharedBound = computeFaTileBudget({ tm: 16, tn: 440 });
  assert.equal(sharedBound.binding, 'shared');
  assert.equal(sharedBound.valid, true); // 229376 B <= 232448 B and regs <= 255
  // One byte over the shared limit invalidates even when registers are slack.
  const sharedOver = computeFaTileBudget({ tm: 16, tn: 448 });
  assert.equal(sharedOver.sharedBytes, 233472);
  assert.equal(sharedOver.valid, false);
  assert.ok(sharedOver.totalRegs <= 255);
  // Register overflow invalidates even when shared is slack (the 192×64 preset shape).
  const regOver = computeFaTileBudget({ tm: 192, tn: 64 });
  assert.equal(regOver.valid, false);
  assert.ok(regOver.sharedBytes <= 232448);
});

/* ---- state adapter + states() contract ---- */

test('computeFaTileBudgetState resolves each preset to a fresh compute result', () => {
  for (const g of GOLDEN) {
    const data = computeFaTileBudgetState(g.id);
    const fresh = computeFaTileBudget({ tm: g.tm, tn: g.tn });
    for (const [key, value] of Object.entries(fresh)) {
      assert.deepEqual(data[key], value, `${g.id}.${key}`);
    }
    assert.equal(data.id, g.id);
    assert.equal(data.tm, g.tm);
    assert.equal(data.tn, g.tn);
    assert.equal(typeof data.summary, 'string');
    assert.ok(Array.isArray(data.values));
  }
});

test('only the four discrete presets exist; unknown or continuous ids fail closed', () => {
  const states = faTileBudgetStates();
  assert.deepEqual(states.map((s) => s.id), ['tm64-tn64', 'tm128-tn64', 'tm192-tn64', 'tm128-tn128']);
  for (const bad of ['tm96-tn64', 'tm128-tn64.5', 'iter-3', '', 'tm128', 'TM128-TN64']) {
    assert.throws(() => computeFaTileBudgetState(bad), /preset/i, `must reject ${JSON.stringify(bad)}`);
  }
});

test('faTileBudgetStates returns label/summary/values consistent with a fresh compute', () => {
  for (const state of faTileBudgetStates()) {
    assert.equal(typeof state.label, 'string');
    assert.equal(typeof state.summary, 'string');
    assert.ok(Array.isArray(state.values));
    for (const pair of state.values) {
      assert.ok(Array.isArray(pair) && pair.length === 2);
      assert.ok(pair.every((v) => typeof v === 'string'));
    }
    const data = computeFaTileBudgetState(state.id);
    assert.equal(data.summary, state.summary);
    assert.deepEqual(data.values, state.values);
    // The emitter/runtime add the state label; the stored summary must not repeat it.
    assert.ok(!state.summary.startsWith(`${state.label}：`), `${state.id} summary must not duplicate its label prefix`);
    // R_aux=28 stays an explicit, visible teaching premise in the textual values.
    assert.ok(state.values.some(([name, value]) => name.includes('R_aux=28') && value === '28 regs/线程'), state.id);
    assert.ok(state.values.some(([name]) => /K\/V 分计/.test(name)), state.id);
  }
});

/* ---- in-place registration upgrade ---- */

test('faTileBudget is upgraded in place with the exact learning contract', () => {
  const registrations = FIGURES.filter((fig) => fig.dim === 'gpu' && fig.slug === SLUG && fig.svg.name === 'faTileBudget');
  assert.equal(registrations.length, 1, 'no duplicate registration');
  assert.equal(pilot.presentation, 'hero');
  assert.equal(pilot.replacesBlock, undefined);
  assert.ok(pilot.afterHeading instanceof RegExp);
  assert.ok(pilot.afterHeading.test('## 3. tile 预算：shared 三份与 register 上限（命题 1）'));
  assert.ok(pilot.learning, 'registration must carry a learning contract');
  assert.equal(pilot.learning.kind, 'parameters');
  assert.equal(pilot.learning.initial, 'tm128-tn64');
  assert.equal(pilot.learning.states, faTileBudgetStates);
  assert.equal(pilot.learning.compute, computeFaTileBudgetState);
  assert.equal(pilot.learning.question, '增大 tile 会先撞哪条资源上限？');
  // GPU 6.3 now carries two learning figures: this tile-budget parameters figure and
  // the FA3 phase stepper (Task 3). The other three figures stay static.
  const chapterFigures = FIGURES.filter((fig) => fig.dim === 'gpu' && fig.slug === SLUG);
  assert.equal(chapterFigures.length, 5);
  assert.equal(chapterFigures.filter((fig) => fig.learning).length, 2);
  assert.equal(chapterFigures.filter((fig) => fig.learning?.kind === 'parameters').length, 1);
});

test('legacy full data-fig anchor is byte-exact while the visible tag is neutral', () => {
  const LEGACY_ANCHOR = '06-low-precision-attention-kernels/03-flashattention-kernel#sig-tile 预算：shared 松（64/227 KB）/ register 紧（252/255）→ T_M=128';
  assert.equal(pilot.title, 'tile 预算：shared 松（64/227 KB）/ register 紧（252/255）→ T_M=128');
  const html = renderRegisteredFigure(pilot, { dataFig: LEGACY_ANCHOR, recolor: identity });
  assert.ok(html.includes(`data-fig="${LEGACY_ANCHOR}"`), 'legacy full data-fig anchor must be preserved byte-for-byte');
  const tag = html.match(/<span class="fig-tag">([^<]*)<\/span>/)?.[1] ?? '';
  assert.equal(tag, 'tile 预算：Q/K/V shared 三份与每线程 register 两条上限');
  assert.ok(/shared/.test(tag) && /register/.test(tag), 'tag names both budgets');
  for (const stale of ['64/227', '252/255', 'T_M=128', '64 KiB', '252']) {
    assert.ok(!tag.includes(stale), `state-neutral tag must not claim ${stale}: ${tag}`);
  }
});

test('svg defaults to desktop tm128-tn64 and consumes the shared compute per state', () => {
  const svg = pilot.svg();
  assert.match(svg, /<svg/);
  assert.match(svg, /viewBox="0 0 720 /);
  assert.equal(svg, pilot.svg({ layout: 'desktop', state: 'tm128-tn64' }));
  assert.match(pilot.svg({ layout: 'mobile', state: 'tm128-tn64' }), /viewBox="0 0 320 /);
  for (const g of GOLDEN) {
    const data = computeFaTileBudgetState(g.id);
    for (const layout of ['desktop', 'mobile']) {
      const out = pilot.svg({ layout, state: g.id });
      // Every textual budget number in the SVG comes from a fresh compute result.
      assert.ok(out.includes(`${data.sharedKiB} KiB`), `${g.id}/${layout} sharedKiB`);
      assert.ok(out.includes(String(data.totalRegs)), `${g.id}/${layout} totalRegs`);
      assert.ok(out.includes(String(data.accumRegs)), `${g.id}/${layout} accumRegs`);
      assert.ok(out.includes(String(data.pRegs)), `${g.id}/${layout} pRegs`);
      assert.ok(out.includes('R_aux=28'), `${g.id}/${layout} R_aux=28`);
      const remainder = data.remainingRegs >= 0 ? `余 ${data.remainingRegs}` : `超限 ${-data.remainingRegs}`;
      assert.ok(out.includes(remainder), `${g.id}/${layout} remainder`);
      assert.ok(out.includes(`T_M=${data.tm}`) || out.includes(`${data.tm}×128`), `${g.id}/${layout} T_M label`);
      // No SMIL and no signature-animation classes in learning SVG.
      assert.doesNotMatch(out, /<animate|<animateMotion|<animateTransform|<set\b/);
      assert.doesNotMatch(out, /class="[^"]*\bsig-/);
    }
  }
});

test('physical Q/K/V tiles and accumulator locations are drawn before the two meters', () => {
  for (const layout of ['desktop', 'mobile']) {
    const out = pilot.svg({ layout, state: 'tm128-tn64' });
    const q = out.indexOf('Q tile');
    const k = out.indexOf('K tile');
    const v = out.indexOf('V tile');
    const acc = out.indexOf('acc_o');
    const sharedMeter = out.indexOf('shared 预算');
    const regMeter = out.indexOf('register 预算');
    for (const [name, idx] of [['Q tile', q], ['K tile', k], ['V tile', v], ['acc_o', acc], ['shared 预算', sharedMeter], ['register 预算', regMeter]]) {
      assert.ok(idx >= 0, `${layout} missing ${name}`);
    }
    assert.ok(Math.max(q, k, v, acc) < Math.min(sharedMeter, regMeter), `${layout} physical objects must precede meters`);
    assert.notEqual(k, v, 'K and V must be separate labeled tiles');
  }
});

/* ---- emitted markup: pre-render, disclosures, spec island ---- */

const DATA_FIG = `${SLUG}#sig-tile`;

test('default markup keeps R_aux=28 outside every closed disclosure', () => {
  const html = renderRegisteredFigure(pilot, { dataFig: DATA_FIG, recolor: identity });
  const outside = html.replace(/<details\b[\s\S]*?<\/details>/g, '');
  assert.ok(outside.includes('R_aux=28'), 'R_aux=28 must be visible outside disclosures');
  // The initial visible SVG panel itself carries the premise.
  const initialPanel = html.match(/<div class="fig-learning-state" data-state="tm128-tn64" data-layout="desktop"[^>]*>([\s\S]*?)<\/div>/);
  assert.ok(initialPanel, 'initial desktop panel missing');
  assert.ok(initialPanel[1].includes('R_aux=28'));
  // The aria-live summary is outside disclosures as well.
  assert.match(outside, /data-learning-summary/);
});

test('registered figure pre-renders 4 states × 2 layouts with a parameters control set', () => {
  const html = renderRegisteredFigure(pilot, { dataFig: DATA_FIG, recolor: identity });
  assert.match(html, /^<figure data-presentation="hero" class="fig fig-learning"/);
  assert.equal((html.match(/<svg\b/g) || []).length, 8);
  assert.match(html, /data-active="tm128-tn64"/);
  assert.match(html, /data-learning-kind="parameters"/);
  assert.doesNotMatch(html, /<animate|<animateMotion|<animateTransform|<set\b/);
  for (const g of GOLDEN) {
    assert.ok(html.includes(`data-text-state="${g.id}"`), `missing text state ${g.id}`);
    for (const layout of ['desktop', 'mobile']) {
      assert.ok(html.includes(`data-state="${g.id}" data-layout="${layout}"`), `missing panel ${g.id}/${layout}`);
    }
  }
  // Parameters kind: native discrete range + reset only; no stepper transport buttons.
  assert.match(html, /<input type="range"[^>]*min="0"[^>]*max="3"[^>]*step="1"[^>]*value="1"/);
  assert.match(html, /<button type="button" data-learning-action="reset">回到默认<\/button>/);
  assert.doesNotMatch(html, /data-learning-action="play"/);
  assert.doesNotMatch(html, /data-learning-action="previous"/);
  assert.doesNotMatch(html, /data-learning-action="next"/);
  assert.match(html, /增大 tile 会先撞哪条资源上限？/);
});

test('textual equivalent tables equal a fresh compute result for every state', () => {
  const html = renderRegisteredFigure(pilot, { dataFig: DATA_FIG, recolor: identity });
  const unescape = (s) => s.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'");
  for (const g of GOLDEN) {
    const section = html.match(new RegExp(`<section data-text-state="${g.id}">([\\s\\S]*?)</section>`));
    assert.ok(section, `text section ${g.id}`);
    const rows = [...section[1].matchAll(/<tr><td>([\s\S]*?)<\/td><td>([\s\S]*?)<\/td><\/tr>/g)]
      .map((m) => [unescape(m[1]), unescape(m[2])]);
    assert.deepEqual(rows, computeFaTileBudgetState(g.id).values, `${g.id} text values must equal fresh compute`);
  }
});

test('serialized spec island equals fresh compute for every state (client toggles only)', () => {
  const html = renderRegisteredFigure(pilot, { dataFig: DATA_FIG, recolor: identity });
  const specMatch = html.match(/<script type="application\/json" data-learning-spec>([\s\S]*?)<\/script>/);
  assert.ok(specMatch, 'spec island missing');
  const spec = JSON.parse(specMatch[1]);
  assert.equal(spec.kind, 'parameters');
  assert.equal(spec.initial, 'tm128-tn64');
  assert.equal(spec.states.length, 4);
  for (const entry of spec.states) {
    const fresh = computeFaTileBudgetState(entry.id);
    assert.deepEqual(entry.data, fresh, `${entry.id} serialized data must equal fresh compute`);
    assert.deepEqual(entry.values, fresh.values, `${entry.id} serialized values`);
    assert.equal(entry.summary, fresh.summary);
  }
  // Emitter standalone works with the same contract (no duplicate DOM ids across 8 panels).
  const standalone = emitLearningFigure({ figure: pilot, dataFig: 'fixture#gpu-pilot', recolor: identity });
  assert.equal((standalone.match(/<svg\b/g) || []).length, 8);
});

/* ---- fix round 1: tick-anchored limit label, headers, wording, wrapping ---- */

test('the 255 limit label sits on the 255 tick; the 0–400 axis end label stays separate', () => {
  const desktop = pilot.svg({ layout: 'desktop', state: 'tm192-tn64' });
  const mobile = pilot.svg({ layout: 'mobile', state: 'tm192-tn64' });
  // tick x = 384 + 255/400*284 = 565.05 (desktop), 16 + 255/400*288 = 199.6 (mobile)
  assert.match(desktop, /x="565\.05"[^>]*>255<\/text>/);
  assert.match(mobile, /x="199\.6"[^>]*>255<\/text>/);
  for (const out of [desktop, mobile]) {
    assert.ok(out.includes('刻度 0–400'), 'axis end label retained');
    assert.doesNotMatch(out, /上限 255/, 'detached top-right limit label removed');
  }
});

test('headers distinguish fp32 accumulators from bf16 P on both layouts', () => {
  assert.ok(pilot.svg({ layout: 'desktop', state: 'tm128-tn64' }).includes('acc_o/acc_s 为 fp32，P 为 bf16'));
  assert.ok(pilot.svg({ layout: 'mobile', state: 'tm128-tn64' }).includes('O/S fp32 · P bf16'));
});

test('binding wording is the unambiguous 绑定, not 紧（绑定）', () => {
  const out = pilot.svg({ layout: 'desktop', state: 'tm128-tn64' });
  assert.ok(out.includes('—— 绑定'));
  assert.doesNotMatch(out, /紧（绑定）/);
});

test('parameters textual-equivalent disclosure uses a kind-specific summary', () => {
  const html = renderRegisteredFigure(pilot, { dataFig: DATA_FIG, recolor: identity });
  assert.ok(html.includes('<summary>文字档位与数值</summary>'));
  assert.doesNotMatch(html, /文字步骤与数值/);
});

test('mobile verdict wraps at spaces without splitting numbers from their units', () => {
  for (const g of GOLDEN) {
    const out = pilot.svg({ layout: 'mobile', state: g.id });
    const lines = [...out.matchAll(/<text[^>]*y="(?:498|512|526)"[^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
    assert.ok(lines.length >= 1, `${g.id} verdict lines`);
    for (let i = 1; i < lines.length; i += 1) {
      assert.ok(!/\d$/.test(lines[i - 1]) || !/^(KiB|regs|%|B)/.test(lines[i]),
        `${g.id} split number/unit across lines: ${lines[i - 1]} | ${lines[i]}`);
    }
  }
  // number+unit glue survives wrapping as one token (nbsp inside the token).
  assert.ok(pilot.svg({ layout: 'mobile', state: 'tm192-tn64' }).includes('80 KiB'));
});

/* ---- fix round 1: freshness-guard root cause + regressions ---- */

const SITE = fileURLToPath(new URL('..', import.meta.url));
const GEN = path.join(SITE, 'src/generated/chapters/gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md');
const DIST_ENTRY = path.join(SITE, 'dist/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/index.html');
const GPU_ROUTE = '/ai-infra-primer/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/';
const runBuildContent = () => execFileSync(process.execPath, [path.join(SITE, 'scripts/build-content.mjs')], { cwd: SITE, stdio: 'pipe' });
const runGpuQa = () => spawnSync(process.execPath, [path.join(SITE, 'scripts/qa-learning-figure.mjs'), `--route=${GPU_ROUTE}`], { cwd: SITE, encoding: 'utf8', timeout: 240000 });

test('freshness guard still fails closed on newer generated mtime or newer generated bytes', (t) => {
  if (!existsSync(DIST_ENTRY) || !existsSync(GEN)) return t.skip('dist or generated chapter missing');
  const origTimes = timesNs(GEN);
  const origBody = readFileSync(GEN, 'utf8');
  const distMtime = statSync(DIST_ENTRY).mtimeMs;
  try {
    // mtime newer than the built page → guard must refuse (before any browser work).
    utimesNs(GEN, distMtime + 5000);
    let r = runGpuQa();
    assert.equal(r.status, 2, 'mtime-newer must exit 2');
    assert.match(r.stderr, /STALE DIST/);
    restoreTimes(GEN, origTimes);
    // generated bytes newer than what dist was built from → guard must refuse.
    writeFileSync(GEN, `${origBody}\n<!-- freshness-regression-probe -->\n`);
    r = runGpuQa();
    assert.equal(r.status, 2, 'generated-content-newer must exit 2');
    assert.match(r.stderr, /STALE DIST/);
  } finally {
    writeFileSync(GEN, origBody);
    restoreTimes(GEN, origTimes);
  }
});

// Genuine source-content negative: mutate the REAL GPU 6.3 chapter, let build-content
// propagate genuinely new bytes, prove the route QA refuses until an astro rebuild, then
// prove a rebuild clears it. Source/generated/dist bytes AND mtimes are saved up front and
// restored in finally, so the workspace is left exactly as found (no rollback false positive:
// the stale verdict here is caused by real new content, not by mtime alone).
const SRC_CHAPTER = path.join(SITE, '..', 'gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md');
const PROBE = '<!-- wf1-task2-freshness-negative-probe -->';
const runAstroBuild = () => execFileSync('npm', ['run', 'build'], { cwd: SITE, stdio: 'pipe', timeout: 420000 });
// Date-based utimes truncates sub-millisecond precision; restore exact nanoseconds so
// repeated test runs leave mtimes bit-identical (python3 os.utime ns= is exact).
const timesNs = (p) => { const s = statSync(p, { bigint: true }); return [s.atimeNs, s.mtimeNs]; };
const restoreTimes = (p, [a, m]) => execFileSync('python3', ['-I', '-c',
  'import os,sys; os.utime(sys.argv[1], ns=(int(sys.argv[2]), int(sys.argv[3])))',
  p, String(a), String(m)], { stdio: 'pipe' });
const utimesNs = (p, ms) => { const ns = BigInt(Math.round(ms * 1e6)); restoreTimes(p, [ns, ns]); };

test('genuine source-chapter change stays STALE DIST until rebuilt, then QA passes again', (t) => {
  if (!existsSync(DIST_ENTRY) || !existsSync(GEN) || !existsSync(SRC_CHAPTER)) return t.skip('dist/generated/source missing');
  const srcBody = readFileSync(SRC_CHAPTER, 'utf8');
  const srcTimes = timesNs(SRC_CHAPTER);
  const genBody = readFileSync(GEN, 'utf8');
  const genTimes = timesNs(GEN);
  const distBody = readFileSync(DIST_ENTRY);
  const distTimes = timesNs(DIST_ENTRY);
  try {
    // 1-2. Real source mutation → build-content must emit genuinely new generated bytes.
    // Retry only to absorb a concurrent build-content.test run regenerating canonical bytes
    // from a pre-probe source snapshot (cross-file concurrency of the existing harness).
    let genNow = '';
    for (let attempt = 0; attempt < 4; attempt += 1) {
      writeFileSync(SRC_CHAPTER, `${srcBody}\n${PROBE}\n`);
      runBuildContent();
      genNow = readFileSync(GEN, 'utf8');
      if (genNow.includes(PROBE)) break;
    }
    assert.ok(genNow.includes(PROBE), 'generated chapter must carry the genuinely new source bytes');
    assert.notEqual(genNow, genBody, 'generated bytes must differ from canonical');
    // 3. Until the site is rebuilt, the route QA must fail closed on real new content.
    let r = runGpuQa();
    assert.equal(r.status, 2, 'genuine newer content must exit 2');
    assert.match(r.stderr, /STALE DIST/);
    // 4. A real astro rebuild propagates the probe into dist and clears the guard.
    let distNow = '';
    for (let attempt = 0; attempt < 2; attempt += 1) {
      runAstroBuild();
      distNow = readFileSync(DIST_ENTRY, 'utf8');
      if (distNow.includes(PROBE)) break;
      runBuildContent();
    }
    assert.ok(distNow.includes(PROBE), 'rebuilt dist must contain the probe content');
    r = runGpuQa();
    if (r.status === 2 && /Chrome unavailable/.test(r.stderr)) return t.skip('Chrome unavailable');
    assert.equal(r.status, 0, `after rebuild the route QA must pass: ${r.stderr.slice(-600)}`);
  } finally {
    writeFileSync(SRC_CHAPTER, srcBody);
    restoreTimes(SRC_CHAPTER, srcTimes);
    writeFileSync(GEN, genBody);
    restoreTimes(GEN, genTimes);
    writeFileSync(DIST_ENTRY, distBody);
    restoreTimes(DIST_ENTRY, distTimes);
  }
});

test('repeated build-content runs preserve mtimes and do not false-positive STALE DIST', (t) => {
  if (!existsSync(DIST_ENTRY) || !existsSync(GEN)) return t.skip('dist or generated chapter missing');
  const before = statSync(GEN).mtimeMs;
  runBuildContent();
  runBuildContent();
  assert.equal(statSync(GEN).mtimeMs, before, 'byte-identical rebuilds must preserve mtime');
  const r = runGpuQa();
  if (r.status === 2 && /Chrome unavailable/.test(r.stderr)) return t.skip('Chrome unavailable');
  assert.equal(r.status, 0, `repeated build/test cycle must not report STALE DIST: ${r.stderr.slice(-600)}`);
});

test('invalid presets are marked 不可行 with a non-color secondary encoding', () => {
  for (const g of GOLDEN.filter((x) => !x.valid)) {
    for (const layout of ['desktop', 'mobile']) {
      const out = pilot.svg({ layout, state: g.id });
      assert.ok(out.includes('不可行'), `${g.id}/${layout} verdict`);
      assert.ok(out.includes(`超限 ${-g.remainingRegs}`), `${g.id}/${layout} overflow amount`);
      // Hatch pattern fills the over-limit segment: shape, not color alone.
      assert.match(out, /<pattern\b[^>]*id="[^"]*hatch"/, `${g.id}/${layout} hatch pattern`);
      assert.match(out, /fill="url\(#[^"]*hatch\)"/, `${g.id}/${layout} hatch usage`);
    }
  }
  for (const g of GOLDEN.filter((x) => x.valid)) {
    const out = pilot.svg({ layout: 'desktop', state: g.id });
    assert.ok(out.includes('可行'), `${g.id} verdict`);
    assert.doesNotMatch(out, /fill="url\(#[^"]*hatch\)"/, `${g.id} must not show overflow hatch`);
  }
});
