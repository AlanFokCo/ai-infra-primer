// W-F1 GPU Task 3: independent timing/phase tests for the shared-compute FA3 phase
// stepper. Golden numbers are pinned verbatim from the task brief AND independently
// recomputed from the chapter §5 formulas inside this file — never read back from the
// implementation. SVG/text/spec values must equal a fresh computeFa3Phase call.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  computeFa3Phase,
  fa3PhaseStates,
} from '../scripts/lib/figures/learning/fa3-pingpong.mjs';
import { FIGURES } from '../scripts/lib/figures/gpu-p06.mjs';
import { emitLearningFigure } from '../scripts/lib/learning-figure.mjs';
import { renderRegisteredFigure } from '../scripts/lib/figure-routing.mjs';

const identity = (svg) => svg;
const SLUG = '06-low-precision-attention-kernels/03-flashattention-kernel';
const pilot = FIGURES.find((fig) => fig.dim === 'gpu' && fig.slug === SLUG && fig.svg.name === 'fa3Pingpong');
const DATA_FIG = `${SLUG}#sig-fa3-pingpong`;
const STATES = ['serial', 'wg1-softmax', 'wg2-softmax', 'next-tile', 'summary'];
const PINGPONG = ['wg1-softmax', 'wg2-softmax', 'next-tile', 'summary'];

/* ---- Step 1: independent timing recomputation from chapter §5 ---- */
// exp2 = T_M*T_N = 128*128; SFU 16 results/cycle/SM @1.83 GHz; each GEMM
// 2*128*128*128 FLOPs at 7.496 TFLOPS/SM, rounded to 0.1 ns THEN summed (S+PV).
// The 74.8% report (740/989.5) is a comparison, not a new measurement.
const r1 = (x) => Math.round(x * 10) / 10;
function expectedTiming() {
  const exp2Count = 128 * 128;
  const sfuCycles = exp2Count / 16;
  const sfuNs = r1(sfuCycles / 1.83);
  const gemmNs = r1((2 * 128 * 128 * 128) / 7.496e12 * 1e9);
  const tcNs = r1(gemmNs * 2);
  const sfuTcPct = r1((sfuNs / tcNs) * 100);
  const serialCeiling = r1((tcNs / (tcNs + sfuNs)) * 100);
  const reportedUtil = r1((740 / 989.5) * 100);
  return { exp2Count, sfuCycles, sfuNs, gemmNs, tcNs, sfuTcPct, serialCeiling, reportedUtil };
}

test('brief golden timing is pinned exactly for every state', () => {
  for (const id of STATES) {
    const d = computeFa3Phase(id);
    assert.equal(d.exp2Count, 16384, `${id} exp2 count`);
    assert.equal(d.sfuCycles, 1024, `${id} SFU cycles`);
    assert.equal(d.sfuNs, 559.6, `${id} SFU ns`);
    assert.equal(d.tcNs, 1119.0, `${id} S+PV TC ns`);
    assert.equal(d.sfuTcPct, 50.0, `${id} SFU/TC %`);
    assert.equal(d.serialCeiling, 66.7, `${id} serial ceiling %`);
    assert.equal(d.reportedUtil, 74.8, `${id} reported util %`);
  }
});

test('timing independently recomputes from the chapter formulas (no hardcoded copy)', () => {
  const exp = expectedTiming();
  assert.equal(exp.sfuNs, 559.6);
  assert.equal(exp.gemmNs, 559.5);
  assert.equal(exp.tcNs, 1119.0);
  for (const id of STATES) {
    const d = computeFa3Phase(id);
    for (const [key, value] of Object.entries(exp)) {
      assert.equal(d[key], value, `${id}.${key}`);
    }
  }
  // Per-GEMM rounding then sum: rounding the raw sum (1119.078→1119.1) is forbidden.
  assert.equal(computeFa3Phase('serial').tcNs, 2 * computeFa3Phase('serial').gemmNs);
});

test('the 74.8% report is framed as a comparison, not a new measurement', () => {
  for (const id of STATES) {
    const d = computeFa3Phase(id);
    const reportRow = d.values.find(([name]) => /报告/.test(name));
    assert.ok(reportRow, `${id} must carry a reported-utilization row`);
    assert.ok(/740\/989\.5/.test(reportRow[1]) || /740\/989\.5/.test(reportRow[0]), `${id} report shows 740/989.5`);
    assert.ok(/对照|非新测量|报告/.test(reportRow[0]), `${id} report labelled as comparison`);
    assert.ok(d.values.some(([name, value]) => /串行天花板/.test(name) && value.includes('66.7')), `${id} serial ceiling row`);
  }
});

test('overlap prose/exhibit qualify the teaching scope and external report (no universal H100 ceiling)', () => {
  const chapter = readFileSync(fileURLToPath(new URL('../../gpu/06-low-precision-attention-kernels/03-flashattention-kernel.md', import.meta.url)), 'utf8');
  const blob = JSON.stringify([computeFa3Phase('serial'), computeFa3Phase('summary')]);
  for (const text of [chapter, blob]) {
    assert.ok(/外部报告|非本章测量/.test(text), '74.8% marked as an external report comparison');
    assert.ok(/CUDA-core/.test(text), 'omitted CUDA-core terms named');
    assert.ok(/不是 H100/.test(text), 'teaching ceiling explicitly not a universal H100 ceiling');
    assert.ok(!/差额只能来自重叠/.test(text), 'whole residual must not be attributed solely to overlap');
    assert.ok(!/H100 上 FA 的 util 天花板就是 2\/3/.test(text), 'no universal H100 ceiling claim');
  }
});

/* ---- states() contract ---- */

test('fa3PhaseStates pins the five brief states in order with consistent label/summary/values', () => {
  const states = fa3PhaseStates();
  assert.deepEqual(states.map((s) => s.id), STATES);
  for (const state of states) {
    assert.equal(typeof state.label, 'string');
    assert.equal(typeof state.summary, 'string');
    assert.ok(Array.isArray(state.values));
    for (const pair of state.values) {
      assert.ok(Array.isArray(pair) && pair.length === 2);
      assert.ok(pair.every((v) => typeof v === 'string'));
    }
    const fresh = computeFa3Phase(state.id);
    assert.equal(state.summary, fresh.summary);
    assert.deepEqual(state.values, fresh.values);
    // The emitter/runtime add the state label; the stored summary must not repeat it.
    assert.ok(!state.summary.startsWith(`${state.label}：`), `${state.id} summary must not duplicate its label prefix`);
  }
});

test('only the five discrete states exist; unknown ids fail closed', () => {
  for (const bad of ['wg3-softmax', 'iter-3', '', 'serial ', 'SUMMARY', 'wg1_softmax']) {
    assert.throws(() => computeFa3Phase(bad), /state/i, `must reject ${JSON.stringify(bad)}`);
  }
});

/* ---- phase complementarity: the core physical invariant ---- */

test('lanes are aligned WG0/WG1/WG2 with load/mma/mma roles in every state', () => {
  for (const id of STATES) {
    const d = computeFa3Phase(id);
    assert.ok(Array.isArray(d.lanes) && d.lanes.length === 3, `${id} three lanes`);
    assert.deepEqual(d.lanes.map((l) => l.wg), ['WG0', 'WG1', 'WG2'], `${id} lane order`);
    assert.deepEqual(d.lanes.map((l) => l.role), ['load', 'mma', 'mma'], `${id} lane roles`);
    const n = d.lanes[0].cells.length;
    assert.ok(n >= 1, `${id} at least one column`);
    for (const lane of d.lanes) assert.equal(lane.cells.length, n, `${id} lanes aligned`);
  }
});

test('no state ever labels both MMA warpgroups on the same single TC lane', () => {
  for (const id of STATES) {
    const d = computeFa3Phase(id);
    const [wg1, wg2] = [d.lanes[1], d.lanes[2]];
    for (let c = 0; c < wg1.cells.length; c += 1) {
      const units = [wg1.cells[c].unit, wg2.cells[c].unit];
      const tcCount = units.filter((u) => u === 'tc').length;
      assert.ok(tcCount <= 1, `${id} column ${c}: both MMA WGs on TC (${units.join(',')})`);
      const sfuCount = units.filter((u) => u === 'sfu').length;
      assert.ok(sfuCount <= 1, `${id} column ${c}: both MMA WGs on SFU (${units.join(',')})`);
    }
  }
});

test('whenever one MMA warpgroup is in SFU the other is in TC (pingpong states fully complementary)', () => {
  for (const id of PINGPONG) {
    const d = computeFa3Phase(id);
    const [wg1, wg2] = [d.lanes[1], d.lanes[2]];
    for (let c = 0; c < wg1.cells.length; c += 1) {
      const units = [wg1.cells[c].unit, wg2.cells[c].unit].sort();
      assert.deepEqual(units, ['sfu', 'tc'], `${id} column ${c} must be exactly one SFU + one TC`);
    }
  }
});

test('serial is the no-overlap counterfactual: WG1 runs TC then SFU, WG2 idle, no overlap column', () => {
  const d = computeFa3Phase('serial');
  const [wg1, wg2] = [d.lanes[1], d.lanes[2]];
  assert.deepEqual(wg1.cells.map((c) => c.unit), ['tc', 'sfu'], 'serial WG1 sequential TC→SFU');
  assert.ok(wg2.cells.every((c) => c.unit === 'idle'), 'serial WG2 idle (not interleaved)');
  // No column may show overlap (one SFU + one TC) in the serial counterfactual.
  for (let c = 0; c < wg1.cells.length; c += 1) {
    const units = [wg1.cells[c].unit, wg2.cells[c].unit];
    assert.ok(!(units.includes('sfu') && units.includes('tc')), `serial column ${c} must not overlap`);
  }
});

test('wg1-softmax and wg2-softmax are complementary snapshots; next-tile advances the tile', () => {
  const a = computeFa3Phase('wg1-softmax');
  const b = computeFa3Phase('wg2-softmax');
  assert.equal(a.lanes[1].cells[0].unit, 'sfu');
  assert.equal(a.lanes[2].cells[0].unit, 'tc');
  assert.equal(b.lanes[1].cells[0].unit, 'tc');
  assert.equal(b.lanes[2].cells[0].unit, 'sfu');
  const nt = computeFa3Phase('next-tile');
  assert.ok(JSON.stringify(nt.lanes) !== JSON.stringify(b.lanes), 'next-tile must differ from wg2-softmax (tile advanced)');
});

/* ---- in-place registration upgrade ---- */

test('fa3Pingpong is upgraded in place with the exact stepper learning contract', () => {
  const registrations = FIGURES.filter((fig) => fig.dim === 'gpu' && fig.slug === SLUG && fig.svg.name === 'fa3Pingpong');
  assert.equal(registrations.length, 1, 'no duplicate FA3 registration');
  assert.equal(pilot.presentation, 'hero');
  assert.equal(pilot.replacesBlock, undefined);
  assert.ok(pilot.afterHeading instanceof RegExp);
  assert.ok(pilot.afterHeading.test('## 5. FA3 逐行讲解：warp specialization、TMA 与 pingpong'));
  assert.ok(pilot.learning, 'registration must carry a learning contract');
  assert.equal(pilot.learning.kind, 'stepper');
  assert.equal(pilot.learning.initial, 'wg1-softmax');
  assert.equal(pilot.learning.states, fa3PhaseStates);
  assert.equal(pilot.learning.compute, computeFa3Phase);
  assert.equal(pilot.learning.question, '为什么串行执行到不了报告的 74.8%？');
});

test('chapter keeps five figures; tile budget stays the only parameters figure, FA3 the only stepper', () => {
  const chapterFigures = FIGURES.filter((fig) => fig.dim === 'gpu' && fig.slug === SLUG);
  assert.equal(chapterFigures.length, 5);
  const learning = chapterFigures.filter((fig) => fig.learning);
  assert.equal(learning.length, 2);
  assert.equal(learning.filter((fig) => fig.learning.kind === 'parameters').length, 1);
  assert.equal(learning.filter((fig) => fig.learning.kind === 'stepper').length, 1);
  const tile = chapterFigures.find((fig) => fig.svg.name === 'faTileBudget');
  assert.equal(tile.learning.initial, 'tm128-tn64', 'completed tile registration preserved');
});

/* ---- svg consumes the shared compute per state/layout ---- */

test('svg defaults to desktop wg1-softmax and consumes the shared compute per state', () => {
  const svg = pilot.svg();
  assert.match(svg, /<svg/);
  assert.match(svg, /viewBox="0 0 720 /);
  assert.equal(svg, pilot.svg({ layout: 'desktop', state: 'wg1-softmax' }));
  assert.match(pilot.svg({ layout: 'mobile', state: 'wg1-softmax' }), /viewBox="0 0 320 /);
  for (const id of STATES) {
    const d = computeFa3Phase(id);
    for (const layout of ['desktop', 'mobile']) {
      const out = pilot.svg({ layout, state: id });
      assert.ok(out.includes('559.6'), `${id}/${layout} SFU ns`);
      assert.ok(out.includes('1119.0'), `${id}/${layout} TC ns`);
      assert.ok(out.includes('66.7'), `${id}/${layout} serial ceiling`);
      assert.ok(out.includes('74.8'), `${id}/${layout} reported util`);
      assert.ok(out.includes('WG0') && out.includes('WG1') && out.includes('WG2'), `${id}/${layout} lanes`);
      // No SMIL and no signature-animation classes in learning SVG.
      assert.doesNotMatch(out, /<animate|<animateMotion|<animateTransform|<set\b/);
      assert.doesNotMatch(out, /class="[^"]*\bsig-/);
      assert.doesNotMatch(out, /<script/, `${id}/${layout} no client arithmetic island in SVG`);
    }
  }
});

test('FA3 registration title/anchor stays exact while the visible tag states the qualified comparison', () => {
  const title = 'FA3 pingpong：WG 间 TC/SFU 相位交错 —— 串行天花板 66.7% < 74.8%';
  const anchor = '06-low-precision-attention-kernels/03-flashattention-kernel#sig-FA3 pingpong：WG 间 TC/SFU 相位交错 —— 串行天花板 66.7% < 74.8%';
  const anchorHtml = '06-low-precision-attention-kernels/03-flashattention-kernel#sig-FA3 pingpong：WG 间 TC/SFU 相位交错 —— 串行天花板 66.7% &lt; 74.8%';
  assert.equal(pilot.title, title);
  const html = renderRegisteredFigure(pilot, { dataFig: anchor, recolor: identity });
  assert.ok(html.includes(`data-fig="${anchorHtml}"`), 'FA3 full data-fig anchor (HTML-escaped) must stay exact');
  assert.ok(html.includes('<span class="fig-tag">FA3 pingpong：WG 间 TC/SFU 相位交错 —— 本教学设定串行上限 66.7% &lt; 外部报告 74.8%</span>'));
  for (const layout of ['desktop', 'mobile']) {
    const out = pilot.svg({ layout, state: 'serial' });
    assert.ok(out.includes('本教学设定串行上限 66.7% &lt; 外部报告 74.8%') || out.includes('本教学设定串行上限 66.7% < 外部报告 74.8%'), `${layout} visible comparison band`);
  }
});

test('the figure preserves the IntraWGOverlap vs UseSchedulerBarrier distinction (no conflation)', () => {
  for (const id of STATES) {
    for (const layout of ['desktop', 'mobile']) {
      const out = pilot.svg({ layout, state: id });
      assert.ok(out.includes('IntraWGOverlap'), `${id}/${layout} IntraWGOverlap named`);
      assert.ok(out.includes('UseSchedulerBarrier'), `${id}/${layout} UseSchedulerBarrier named`);
      assert.ok(out.includes('fwd_step'), `${id}/${layout} intra-WG pipeline named`);
      assert.ok(out.includes('L352-355'), `${id}/${layout} scheduler gate anchor named`);
    }
  }
});

/* ---- emitted markup: pre-render, disclosures, spec island ---- */

test('registered figure pre-renders 5 states × 2 layouts with a stepper control set', () => {
  const html = renderRegisteredFigure(pilot, { dataFig: DATA_FIG, recolor: identity });
  assert.match(html, /^<figure data-presentation="hero" class="fig fig-learning"/);
  assert.equal((html.match(/<svg\b/g) || []).length, 10);
  assert.match(html, /data-active="wg1-softmax"/);
  assert.match(html, /data-learning-kind="stepper"/);
  assert.doesNotMatch(html, /<animate|<animateMotion|<animateTransform|<set\b/);
  for (const id of STATES) {
    assert.ok(html.includes(`data-text-state="${id}"`), `missing text state ${id}`);
    for (const layout of ['desktop', 'mobile']) {
      assert.ok(html.includes(`data-state="${id}" data-layout="${layout}"`), `missing panel ${id}/${layout}`);
    }
  }
  assert.match(html, /<button type="button" data-learning-action="previous">上一步<\/button>/);
  assert.match(html, /<button type="button" data-learning-action="next">下一步<\/button>/);
  assert.match(html, /<button type="button" data-learning-action="play" aria-pressed="false">播放<\/button>/);
  assert.match(html, /<button type="button" data-learning-action="reset">回到默认<\/button>/);
  assert.match(html, /<input type="range"[^>]*min="0"[^>]*max="4"[^>]*step="1"[^>]*value="1"/);
  assert.match(html, /为什么串行执行到不了报告的 74\.8%？/);
  assert.ok(html.includes('<summary>文字步骤与数值</summary>'));
});

test('textual equivalent tables equal a fresh compute result for every state', () => {
  const html = renderRegisteredFigure(pilot, { dataFig: DATA_FIG, recolor: identity });
  const unescape = (s) => s.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'");
  for (const id of STATES) {
    const section = html.match(new RegExp(`<section data-text-state="${id}">([\\s\\S]*?)</section>`));
    assert.ok(section, `text section ${id}`);
    const rows = [...section[1].matchAll(/<tr><td>([\s\S]*?)<\/td><td>([\s\S]*?)<\/td><\/tr>/g)]
      .map((m) => [unescape(m[1]), unescape(m[2])]);
    assert.deepEqual(rows, computeFa3Phase(id).values, `${id} text values must equal fresh compute`);
  }
});

test('serialized spec island equals fresh compute for every state (client toggles only)', () => {
  const html = renderRegisteredFigure(pilot, { dataFig: DATA_FIG, recolor: identity });
  const specMatch = html.match(/<script type="application\/json" data-learning-spec>([\s\S]*?)<\/script>/);
  assert.ok(specMatch, 'spec island missing');
  const spec = JSON.parse(specMatch[1]);
  assert.equal(spec.kind, 'stepper');
  assert.equal(spec.initial, 'wg1-softmax');
  assert.equal(spec.states.length, 5);
  for (const entry of spec.states) {
    const fresh = computeFa3Phase(entry.id);
    assert.deepEqual(entry.data, fresh, `${entry.id} serialized data must equal fresh compute`);
    assert.deepEqual(entry.values, fresh.values, `${entry.id} serialized values`);
    assert.equal(entry.summary, fresh.summary);
  }
  const standalone = emitLearningFigure({ figure: pilot, dataFig: 'fixture#gpu-fa3', recolor: identity });
  assert.equal((standalone.match(/<svg\b/g) || []).length, 10);
});

/* ---- fix round 1: canonical S/PV index order + wrap integrity ---- */

test('next-tile uses canonical S-GEMM(n)+PV-GEMM(n+1) then softmax(n), never the swapped pairing', () => {
  const d = computeFa3Phase('next-tile');
  const blob = JSON.stringify(d);
  assert.ok(blob.includes('S-GEMM(n)+PV-GEMM(n+1)'), 'canonical issued pair present');
  assert.ok(!blob.includes('S-GEMM(n+1)+PV-GEMM(n)'), 'swapped S/PV pairing forbidden');
  assert.ok(d.summary.includes('softmax(n)'), 'summary softmax(n)');
  assert.ok(!d.summary.includes('softmax(n+1)'), 'summary must not lag softmax to n+1');
  // Lane model consistent with the canonical pairing: SFU does softmax(n).
  const sfuCell = d.lanes[2].cells[0];
  assert.equal(sfuCell.unit, 'sfu');
  assert.ok(sfuCell.label.includes('softmax(n)') && !sfuCell.label.includes('softmax(n+1)'));
  const tcCell = d.lanes[1].cells[0];
  assert.equal(tcCell.unit, 'tc');
  assert.ok(tcCell.label.includes('S(n)+PV(n+1)'), 'TC lane holds the issued S(n)+PV(n+1) pair');
  // Rendered SVG (both layouts) carries canonical, not swapped.
  for (const layout of ['desktop', 'mobile']) {
    const out = pilot.svg({ layout, state: 'next-tile' });
    assert.ok(out.includes('S-GEMM(n)+PV-GEMM(n+1)'), `${layout} canonical in SVG`);
    assert.ok(!out.includes('S-GEMM(n+1)+PV-GEMM(n)'), `${layout} swapped forbidden in SVG`);
  }
  // Emitted text/spec artifacts carry canonical, not swapped.
  const html = renderRegisteredFigure(pilot, { dataFig: DATA_FIG, recolor: identity });
  assert.ok(html.includes('S-GEMM(n)+PV-GEMM(n+1)'));
  assert.ok(!html.includes('S-GEMM(n+1)+PV-GEMM(n)'));
});

test('wrap keeps code identifiers atomic (no mid-token breaks) and glues number/unit with NBSP', () => {
  const textNodes = (svg) => [...svg.matchAll(/<text[^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
  for (const layout of ['desktop', 'mobile']) {
    const nodes = textNodes(pilot.svg({ layout, state: 'next-tile' }));
    for (const ident of ['S-GEMM(n)+PV-GEMM(n+1)', 'wg_wait=-1', 'L352-355']) {
      assert.ok(nodes.some((t) => t.includes(ident)), `${layout} identifier ${ident} must stay whole in one text node`);
    }
    for (const t of nodes) {
      assert.ok(!/(PV-|wg_wait=|L352|S-GEMM\(n\)\+)$/.test(t), `${layout} line ends mid-identifier: ${t}`);
      assert.ok(!/^(GEMM|-1）|-355)/.test(t), `${layout} line starts with identifier tail: ${t}`);
    }
    const wnodes = textNodes(pilot.svg({ layout, state: 'wg1-softmax' }));
    assert.ok(wnodes.some((t) => t.includes('559.6\u00A0ns')), `${layout} number/unit glued with NBSP`);
  }
});
