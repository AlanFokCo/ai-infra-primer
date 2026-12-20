import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  computeContinuousMini,
  continuousMiniStates,
} from '../scripts/lib/figures/learning/continuous-batching.mjs';
import { FIGURES } from '../scripts/lib/figures/inference-part04.mjs';
import { emitLearningFigure } from '../scripts/lib/learning-figure.mjs';
import { renderRegisteredFigure } from '../scripts/lib/figure-routing.mjs';

const identity = (svg) => svg;

const pilot = FIGURES.find(
  (fig) =>
    fig.dim === 'inference' &&
    fig.slug === '04-scheduling-and-batching/01-continuous-batching' &&
    fig.replacesBlock === 0,
);

/* ---- Step 1: exact shared-compute golden states (verbatim from the brief) ---- */

test('computeContinuousMini pins the brief golden states', () => {
  assert.equal(computeContinuousMini(2).r5Static, 'not-arrived');
  assert.equal(computeContinuousMini(3).r5Static, 'waiting');
  assert.equal(computeContinuousMini(3).r5Continuous, 'running');
  assert.equal(computeContinuousMini(3).staticRows.find((r) => r.id === 'R1').cells[2], 'idle');
  assert.equal(computeContinuousMini(3).continuousRows.find((r) => r.id === 'R1').cells[2], 'done');
});

test('numeric preset IDs and iter-N state IDs normalize to one clamped integer', () => {
  assert.deepEqual(computeContinuousMini('iter-3'), computeContinuousMini(3));
  assert.equal(computeContinuousMini(2).id, 'iter-2');
  assert.equal(computeContinuousMini('iter-0').id, 'iter-0');
  assert.equal(computeContinuousMini(8).id, 'iter-8');
  // clamped to integer 0…8
  assert.equal(computeContinuousMini(99).id, 'iter-8');
  assert.equal(computeContinuousMini(-5).id, 'iter-0');
  assert.equal(computeContinuousMini('iter-8').id, 'iter-8');
});

test('R1–R4 lengths are generated from [2,4,3,8] with eight cells per row', () => {
  const lengths = [2, 4, 3, 8];
  const data = computeContinuousMini(8);
  assert.deepEqual(data.staticRows.map((r) => r.id), ['R1', 'R2', 'R3', 'R4']);
  assert.deepEqual(data.continuousRows.map((r) => r.id), ['R1', 'R2', 'R3', 'R4']);
  data.staticRows.forEach((row, i) => {
    assert.equal(row.length, lengths[i]);
    assert.equal(row.cells.length, 8);
  });
  data.continuousRows.forEach((row, i) => {
    assert.equal(row.length, lengths[i]);
    assert.equal(row.cells.length, 8);
  });
});

test('iteration 8 static R1–R4 counts independently: useful=17 idle=15 ratio=17/32, R5 excluded', () => {
  const data = computeContinuousMini(8);
  // Independently recount from the returned cells, not from a reported total.
  let useful = 0;
  let idle = 0;
  for (const row of data.staticRows) {
    assert.ok(['R1', 'R2', 'R3', 'R4'].includes(row.id), 'R5 must not be a counted static row');
    for (const cell of row.cells) {
      if (cell === 'useful') useful += 1;
      else if (cell === 'idle') idle += 1;
    }
  }
  assert.equal(useful, 17);
  assert.equal(idle, 15);
  assert.equal(useful + idle, 32);
  const ratio = data.values.find(([name]) => /static 利用率/.test(name));
  assert.ok(ratio, 'static utilization must be reported as a value pair');
  assert.equal(ratio[1], '17/32');
  // R5 is excluded from the count but still waits in static at iteration 8.
  assert.equal(data.r5Static, 'waiting');
  assert.ok(!data.staticRows.some((r) => r.id === 'R5'));
});

test('intermediate ratios are revealed-window scoped; 17/32 remains final-only', () => {
  const ratioOf = (n) => {
    const pair = computeContinuousMini(n).values.find(([name]) => /static 利用率/.test(name));
    assert.ok(pair, `missing utilization at iter ${n}`);
    return pair;
  };
  const [it3Label, it3] = ratioOf(3);
  assert.equal(it3, '11/12');
  assert.match(it3Label, /截至当前已揭示窗口/);
  const [it5Label, it5] = ratioOf(5);
  assert.equal(it5, '14/20');
  assert.match(it5Label, /截至当前已揭示窗口/);
  const [it8Label, it8] = ratioOf(8);
  assert.equal(it8, '17/32');
  assert.match(it8Label, /R1–R4 全程/);
  for (let n = 0; n < 8; n += 1) assert.notEqual(ratioOf(n)[1], '17/32');
  // The rendered SVG carries the same qualifier on both layouts.
  for (const layout of ['desktop', 'mobile']) {
    assert.match(pilot.svg({ layout, state: 'iter-3' }), /截至当前已揭示窗口/);
    assert.match(pilot.svg({ layout, state: 'iter-8' }), /R1–R4 全程/);
  }
});

test('occupied-idle has a non-color secondary encoding, future stays faint, counts are window-scoped', () => {
  const svg = pilot.svg({ layout: 'desktop', state: 'iter-3' });
  // occupied-idle: muted fill + diagonal hatch (not color alone)
  assert.match(svg, /fill="var\(--fig-data-fill-strong\)"/);
  assert.match(svg, /stroke="var\(--ink-faint\)" stroke-width="1" opacity="0.7"/);
  assert.match(svg, /空转（占用）/);
  // future: no fill, very faint dashed outline, distinct from occupied-idle
  assert.match(svg, /fill="none" stroke="var\(--rule-soft\)" stroke-dasharray="2 3" opacity="0.32"/);
  const valuesAt = (n) => computeContinuousMini(n).values;
  const pick = (n, re) => valuesAt(n).find(([name]) => re.test(name));
  const useful3 = pick(3, /static 有用/);
  const idle3 = pick(3, /static 空转/);
  const ratio3 = pick(3, /static 利用率/);
  for (const pair of [useful3, idle3, ratio3]) assert.match(pair[0], /截至当前已揭示窗口/);
  assert.equal(useful3[1], '11');
  assert.equal(idle3[1], '1');
  assert.match(idle3[0], /空转（占用）/);
  const useful8 = pick(8, /static 有用/);
  const idle8 = pick(8, /static 空转/);
  const ratio8 = pick(8, /static 利用率/);
  for (const pair of [useful8, idle8, ratio8]) assert.match(pair[0], /R1–R4 全程/);
  assert.equal(useful8[1], '17');
  assert.equal(idle8[1], '15');
  assert.equal(ratio8[1], '17/32');
});

test('continuous finished cells become done, never idle, and no continuous utilization is computed', () => {
  for (let n = 0; n <= 8; n += 1) {
    const data = computeContinuousMini(n);
    for (const row of data.continuousRows) {
      assert.ok(!row.cells.includes('idle'), `continuous row ${row.id} must not contain idle at iter ${n}`);
    }
    assert.ok(
      !data.values.some(([name]) => /continuous.*利用率/.test(name)),
      'no continuous utilization may be reported',
    );
  }
  const done = computeContinuousMini(8).continuousRows.find((r) => r.id === 'R1');
  assert.equal(done.cells.filter((c) => c === 'done').length, 6);
});

test('R5 is absent before iteration 3, waits in static and runs in continuous from iteration 3', () => {
  for (let n = 0; n <= 2; n += 1) {
    assert.equal(computeContinuousMini(n).r5Static, 'not-arrived');
    assert.equal(computeContinuousMini(n).r5Continuous, 'not-arrived');
  }
  for (let n = 3; n <= 8; n += 1) {
    assert.equal(computeContinuousMini(n).r5Static, 'waiting');
    assert.equal(computeContinuousMini(n).r5Continuous, 'running');
  }
});

test('cells before the current iteration are revealed; later cells stay future', () => {
  const data = computeContinuousMini(3);
  const r1 = data.staticRows.find((r) => r.id === 'R1');
  assert.deepEqual(r1.cells, ['useful', 'useful', 'idle', 'future', 'future', 'future', 'future', 'future']);
  const c1 = data.continuousRows.find((r) => r.id === 'R1');
  assert.deepEqual(c1.cells, ['useful', 'useful', 'done', 'future', 'future', 'future', 'future', 'future']);
  const all = computeContinuousMini(0);
  for (const row of [...all.staticRows, ...all.continuousRows]) {
    assert.ok(row.cells.every((c) => c === 'future'));
  }
});

/* ---- states() contract ---- */

test('continuousMiniStates returns iter-0…iter-8 with label/summary/values', () => {
  const states = continuousMiniStates();
  assert.deepEqual(states.map((s) => s.id), [
    'iter-0', 'iter-1', 'iter-2', 'iter-3', 'iter-4', 'iter-5', 'iter-6', 'iter-7', 'iter-8',
  ]);
  for (const state of states) {
    assert.equal(typeof state.label, 'string');
    assert.equal(typeof state.summary, 'string');
    assert.ok(Array.isArray(state.values));
    for (const pair of state.values) {
      assert.ok(Array.isArray(pair) && pair.length === 2);
      assert.ok(pair.every((v) => typeof v === 'string'));
    }
    // states() and compute() must agree on summary/values for the same id.
    const data = computeContinuousMini(state.id);
    assert.equal(data.summary, state.summary);
    assert.deepEqual(data.values, state.values);
  }
});

/* ---- no aggregate workload leakage in any state or layout ---- */

test('every state and both SVG layouts contain neither 23.4 nor 960 / 4096', () => {
  for (const state of continuousMiniStates()) {
    for (const layout of ['desktop', 'mobile']) {
      const svg = pilot.svg({ layout, state: state.id });
      assert.doesNotMatch(svg, /23\.4/, `${state.id}/${layout} leaks aggregate 23.4`);
      assert.doesNotMatch(svg, /960\s*\/\s*4096/, `${state.id}/${layout} leaks aggregate 960 / 4096`);
    }
  }
});

/* ---- in-place registration upgrade ---- */

test('staticVsContinuous is upgraded in place with the shared-compute learning contract', () => {
  assert.ok(pilot, 'pilot registration must exist');
  assert.equal(pilot.replacesBlock, 0);
  assert.equal(pilot.presentation, 'hero');
  assert.equal(pilot.svg.name, 'staticVsContinuous');
  assert.ok(pilot.learning, 'registration must carry a learning contract');
  assert.equal(pilot.learning.kind, 'stepper');
  assert.equal(pilot.learning.initial, 'iter-3');
  assert.equal(pilot.learning.states, continuousMiniStates);
  assert.equal(pilot.learning.compute, computeContinuousMini);
  assert.equal(pilot.learning.question, 'R5 为什么不能进入 static batch？');
});

test('svg defaults to desktop iteration 3 and consumes the shared compute', () => {
  const svg = pilot.svg();
  assert.match(svg, /<svg/);
  assert.match(svg, /viewBox="0 0 720 /);
  // default state is iter-3: R1 has two useful cells then an idle cell in static.
  const explicit = pilot.svg({ layout: 'desktop', state: 'iter-3' });
  assert.equal(svg, explicit);
  const mobile = pilot.svg({ layout: 'mobile', state: 'iter-3' });
  assert.match(mobile, /viewBox="0 0 320 /);
});

test('registered learning figure pre-renders 9 states × 2 layouts with no SMIL and a spec island', () => {
  const html = renderRegisteredFigure(pilot, {
    dataFig: '04-scheduling-and-batching/01-continuous-batching#block-0',
    recolor: identity,
  });
  assert.match(html, /^<figure data-presentation="hero" class="fig fig-learning"/);
  assert.equal((html.match(/<svg\b/g) || []).length, 18);
  assert.match(html, /data-active="iter-3"/);
  assert.match(html, /data-learning-kind="stepper"/);
  assert.doesNotMatch(html, /<animate|<animateMotion|<animateTransform|<set\b/);
  for (const state of continuousMiniStates()) {
    assert.ok(html.includes(`data-text-state="${state.id}"`), `missing text state ${state.id}`);
  }
  const specMatch = html.match(/<script type="application\/json" data-learning-spec>([\s\S]*?)<\/script>/);
  assert.ok(specMatch, 'spec island missing');
  const spec = JSON.parse(specMatch[1]);
  assert.equal(spec.initial, 'iter-3');
  assert.equal(spec.states.length, 9);
  assert.equal(spec.states[3].data.r5Static, 'waiting');
  assert.equal(spec.states[3].data.r5Continuous, 'running');
  assert.equal(spec.states[8].data.staticRows.find((r) => r.id === 'R1').cells[2], 'idle');
  // no aggregate leakage in the serialized spec either
  assert.doesNotMatch(specMatch[1], /23\.4|960\s*\/\s*4096/);
});

test('emitter rejects a duplicated pilot registration anchor (single in-place upgrade)', () => {
  const registrations = FIGURES.filter(
    (fig) =>
      fig.dim === 'inference' &&
      fig.slug === '04-scheduling-and-batching/01-continuous-batching' &&
      fig.replacesBlock === 0,
  );
  assert.equal(registrations.length, 1, 'must not create a second block-0 registration');
  // emitter still works standalone with the same contract
  const html = emitLearningFigure({ figure: pilot, dataFig: 'fixture#pilot', recolor: identity });
  assert.equal((html.match(/<svg\b/g) || []).length, 18);
});
